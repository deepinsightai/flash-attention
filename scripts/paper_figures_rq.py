"""Per-question figures that put the new sessions next to the earlier A100 session (2026-11-14).

# AI-assisted: whole script. Uses helpers of scripts/paper_figures*.py.

    python -m scripts.paper_figures_rq

New session = solid lines. Earlier session = dashed lines. Each ratio is computed inside one session; absolute times are compared
across sessions only in the agreement panel, where the quantity plotted is new/old of the same configuration (a reproducibility check).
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

from scripts.paper_figures import COL, LABEL, MK, stage  # noqa: E402
from scripts.paper_figures_extra import h100_stage, xticks  # noqa: E402
from study import analysis  # noqa: E402


def old_stage(old: Path, name: str, base=None) -> pd.DataFrame:
    f = glob.glob(str((base or old) / name / "*" / "runs.csv"))[0]
    d = analysis.normalize(pd.read_csv(f))
    return d[d.precision == "BF16"]


def old_rq2(old: Path, mirror: Path) -> pd.DataFrame:
    parts = [old_stage(old, "results_rq2_v2"), old_stage(old, "results_rq2_newbwd"), old_stage(mirror, "results_rq2_fa1venv")]
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------------------------- RQ1
def fig_rq1_sessions(root, old, out, tab):
    new = analysis.summarize(stage(root, "rq1_S1"))
    prev = analysis.summarize(old_stage(old, "results_primary"))
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5), gridspec_kw={"width_ratios": [1, 1.15]})
    g = lambda s, m: s[(s.method == m) & (s["mask"] == "noncausal") & (s.pass_type == "forward_backward")].sort_values("N")  # noqa: E731
    for m in ("flash_attn", "sdpa_efficient", "naive", "performer", "linformer"):
        c = COL[m]
        a, b = g(new, m), g(prev, m)
        ax[0].plot(a.N, a["median"], color=c, marker=MK[m], ms=3, lw=1, label=LABEL[m])
        ax[0].plot(b.N, b["median"], color=c, ls="--", lw=1, marker=MK[m], ms=3, mfc="none")
    ax[0].set_yscale("log")
    xticks(ax[0])
    ax[0].set_xlabel("sequence length N")
    ax[0].set_ylabel("forward+backward runtime (ms)")
    ax[0].set_title("(a) solid: 2026-11-28, dashed (open): 2026-11-14", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=5.5, loc="upper left")
    k = ["method", "mask", "pass_type", "N"]
    m = prev.merge(new, on=k, suffixes=("_old", "_new"))
    m["r"] = m.median_new / m.median_old
    m = m[~((m.method == "performer") & (m["mask"] == "causal") & (m.pass_type != "forward"))]
    m.to_csv(tab / "prev_agreement_absolute_S1.csv", index=False)
    rng = np.random.default_rng(0)
    for mm, mk in (("flash_attn", "o"), ("sdpa_flash", "D"), ("sdpa_efficient", "^"), ("naive", "s"), ("sdpa_math", "v"), ("rabe_staats", "<"), ("performer", "*"), ("linformer", ">")):
        q = m[m.method == mm]
        ax[1].scatter(q.N * (1 + rng.uniform(-0.04, 0.04, len(q))), q.r, s=9, marker=mk, color=COL.get(mm, "k"), label=LABEL[mm])
    ax[1].axhspan(0.97, 1.03, color="gray", alpha=0.18, lw=0)
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].set_xscale("log", base=2)
    ax[1].set_ylim(0.85, 1.25)
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("runtime, new / earlier session")
    ax[1].set_title("(b) every configuration (band: $\\pm$3%)", fontsize=7.5)
    ax[1].legend(frameon=False, fontsize=5, ncol=2, loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq1_sessions.pdf")
    plt.close(fig)
    # speedups at the shapes S1-S4 (common largest N for naive), for the shapes table
    rows = []
    for k_, name in (("S1", "rq1_S1"), ("S2", "rq1_S2"), ("S3", "rq1_S3"), ("S4", "rq1_S4")):
        d = stage(root, name)
        for base in ("naive", "sdpa_efficient", "sdpa_flash", "sdpa_cudnn"):
            t = analysis.speedups(d[d.method.isin([base, "flash_attn"])], baseline=base)
            t = t[(t.method == "flash_attn") & (t.pass_type == "forward_backward")]
            t = t.assign(shape=k_, baseline_name=base)
            rows.append(t)
    pd.concat(rows).to_csv(tab / "rq1_speedups_all_shapes.csv", index=False)
    # memory ratio naive / FA2 at the largest N both completed, per shape
    mem = []
    for k_, name in (("S1", "rq1_S1"), ("S2", "rq1_S2"), ("S3", "rq1_S3"), ("S4", "rq1_S4")):
        s = analysis.summarize(stage(root, name))
        q = s[(s["mask"] == "noncausal") & (s.pass_type == "forward_backward")].pivot_table(index="N", columns="method", values="peak_memory_mb")
        q = q.dropna(subset=["naive", "flash_attn"])
        n = q.index.max()
        mem.append(dict(shape=k_, N=n, naive_MB=q.loc[n, "naive"], fa2_MB=q.loc[n, "flash_attn"], ratio=q.loc[n, "naive"] / q.loc[n, "flash_attn"]))
    pd.DataFrame(mem).to_csv(tab / "rq1_memory_ratio_by_shape.csv", index=False)


# ------------------------------------------------------------------------------------------------------------- RQ2
def fig_rq2_sessions(root, old, mirror, out, tab):
    new = analysis.summarize(stage(root, "rq2_h128"))
    prev = analysis.summarize(old_rq2(old, mirror))
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.4))
    rows = []
    for tag, s, ls in (("2026-11-28", new, "-"), ("2026-11-14", prev, "--")):
        for pt, c in (("forward", "tab:blue"), ("forward_backward", "tab:red")):
            v = s[(s["mask"] == "noncausal") & (s.pass_type == pt)].pivot_table(index="N", columns="method", values="median")
            til = v.triton_naive / v.triton_fa2
            eng = v.triton_fa2 / v.flash_attn
            for a, y in ((ax[0], til), (ax[1], eng)):
                a.plot(y.index, y, ls, color=c, marker="o", ms=3, lw=1, mfc=c if ls == "-" else "none", label=f"{pt.replace('_', '+')}, {tag}")
            rows += [dict(session=tag, pass_type=pt, N=n, tiling=til[n], engineering=eng.get(n, np.nan)) for n in v.index]
        fa1 = s[(s["mask"] == "noncausal") & (s.pass_type == "forward")].pivot_table(index="N", columns="method", values="median")
        if "flash_attn_v1" in fa1:
            ax[2].plot(fa1.index, fa1.flash_attn_v1 / fa1.flash_attn, ls, color="tab:gray", marker="o", ms=3, lw=1, mfc="tab:gray" if ls == "-" else "none", label=f"official FA1 / FA2, {tag}")
    pd.DataFrame(rows).to_csv(tab / "rq2_ratios_both_sessions.csv", index=False)
    for a, t in zip(ax, ("(a) tiling: Triton naive / Triton FA2", "(b) engineering: Triton FA2 / official FA2", "(c) official FA1 / official FA2, forward")):
        a.axhline(1, color="k", lw=0.6)
        a.set_xscale("log", base=2)
        a.set_xlabel("sequence length N")
        a.set_title(t, fontsize=7)
    ax[0].set_ylabel("ratio (slower / faster kernel)")
    ax[0].legend(frameon=False, fontsize=4.8)
    ax[2].legend(frameon=False, fontsize=5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq2_sessions.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- RQ3
def fig_rq3_sessions(root, old, out, tab):
    new = stage(root, "rq1_S1")
    prev = old_stage(old, "results_primary")
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
    rows = []
    for tag, d, ls in (("2026-11-28", new, "-"), ("2026-11-14", prev, "--")):
        for approx, c in (("performer", "tab:purple"), ("linformer", "tab:pink")):
            t = analysis.speedups(d[d.method.isin([approx, "flash_attn"])], baseline=approx)
            t = t[(t.method == "flash_attn") & (t.pass_type == "forward_backward") & (t["mask"] == "noncausal")].sort_values("N")
            ax[0].plot(t.N, t.speedup, ls, color=c, marker="o", ms=3, lw=1, mfc=c if ls == "-" else "none", label=f"vs {approx}, {tag}")
            ax[0].fill_between(t.N, t.ci_lo, t.ci_hi, color=c, alpha=0.15, lw=0)
            rows.append(t.assign(session=tag, approx=approx))
        s = analysis.summarize(d)
        for m, c in (("flash_attn", "black"), ("performer", "tab:purple"), ("linformer", "tab:pink")):
            h = s[(s.method == m) & (s["mask"] == "noncausal") & (s.pass_type == "forward_backward")].sort_values("N")
            ax[1].plot(h.N, h.peak_memory_mb, ls, color=c, marker="o", ms=3, lw=1, mfc=c if ls == "-" else "none", label=f"{LABEL[m]}, {tag}" if tag == "2026-11-28" else None)
    pd.concat(rows).to_csv(tab / "rq3_crossover_both_sessions.csv", index=False)
    ax[0].axhline(1, color="k", lw=0.7)
    ax[0].set_yscale("log")
    xticks(ax[0])
    ax[0].set_xlabel("sequence length N")
    ax[0].set_ylabel("FA2 faster by (x); below 1: approx. wins")
    ax[0].set_title("(a) crossover, non-causal fwd+bwd (dashed: earlier)", fontsize=7)
    ax[0].legend(frameon=False, fontsize=5)
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    xticks(ax[1])
    ax[1].set_yscale("log")
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("peak extra memory (MB)")
    ax[1].set_title("(b) memory of exact vs approximate", fontsize=7)
    ax[1].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq3_sessions.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- RQ4
def fig_rq4_sessions(root, old, out, tab):
    new = stage(root, "rq1_S1")
    prev = old_stage(old, "results_primary")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.4))
    rows = []
    for k, (base, ttl) in enumerate((("naive", "(a) FA2 over naive"), ("sdpa_efficient", "(b) FA2 over mem-efficient"))):
        for tag, d, ls in (("2026-11-28", new, "-"), ("2026-11-14", prev, "--")):
            t = analysis.speedups(d[d.method.isin([base, "flash_attn"])], baseline=base)
            t = t[(t.method == "flash_attn") & (t.pass_type == "forward_backward")]
            rows.append(t.assign(session=tag, baseline_name=base))
            for mask, c in (("noncausal", "tab:blue"), ("causal", "tab:red")):
                h = t[t["mask"] == mask].sort_values("N")
                ax[k].plot(h.N, h.speedup, ls, color=c, marker="o", ms=3, lw=1, mfc=c if ls == "-" else "none", label=f"{mask.replace('non', 'non-')}, {tag}")
        ax[k].set_xscale("log", base=2)
        ax[k].axhline(1, color="k", lw=0.6)
        ax[k].set_xlabel("sequence length N")
        ax[k].set_title(ttl, fontsize=7.5)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("speedup (x), forward+backward")
    ax[0].legend(frameon=False, fontsize=4.8)
    pd.concat(rows).to_csv(tab / "rq4_speedups_both_sessions.csv", index=False)
    # (c) mask ratio per method at 16K, both sessions
    for tag, d, mk, c in (("2026-11-28", new, "o", "tab:blue"), ("2026-11-14", prev, "s", "tab:orange")):
        s = analysis.summarize(d)
        q = s[(s.N == 16384) & (s.pass_type == "forward_backward")].pivot_table(index="method", columns="mask", values="median")
        q["ratio"] = q.causal / q.noncausal
        q = q.dropna()
        q = q[~q.index.isin(["performer"]) | (tag == "2026-11-28")]
        for i, m in enumerate(["sdpa_flash", "flash_attn", "sdpa_efficient", "rabe_staats", "sdpa_math", "naive"]):
            if m in q.index:
                ax[2].scatter(q.loc[m, "ratio"], i + (0.12 if tag == "2026-11-14" else -0.12), marker=mk, color=c, s=14, label=tag if m == "sdpa_flash" else None)
    ax[2].set_yticks(range(6))
    ax[2].set_yticklabels([LABEL[m] for m in ["sdpa_flash", "flash_attn", "sdpa_efficient", "rabe_staats", "sdpa_math", "naive"]], fontsize=6)
    ax[2].axvline(0.5, color="gray", ls=":", lw=0.7)
    ax[2].axvline(1, color="k", lw=0.6)
    ax[2].set_xscale("log")
    ax[2].set_xticks([0.5, 1, 2])
    ax[2].set_xticklabels(["0.5", "1", "2"])
    ax[2].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[2].set_xlabel("causal / non-causal time (16K)")
    ax[2].set_title("(c) who benefits from the mask", fontsize=7.5)
    ax[2].legend(frameon=False, fontsize=5.5, loc="lower right")
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq4_sessions.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- RQ6
def fig_rq6(root, h, old, out, tab):
    new = stage(root, "rq1_S1")
    prev = old_stage(old, "results_primary")
    H = h100_stage(h, "lineage_S1")
    fig, ax = plt.subplots(2, 2, figsize=(7.1, 4.5))
    # (a) library SDPA backends over official FA2 on A100, both sessions
    rows = []
    for tag, d, ls in (("2026-11-28", new, "-"), ("2026-11-14", prev, "--")):
        for m in ("sdpa_flash", "sdpa_cudnn", "sdpa_efficient", "sdpa_math"):
            if m not in set(d.method):
                continue
            t = analysis.speedups(d[d.method.isin([m, "flash_attn"])], baseline=m)
            t = t[(t.method == "flash_attn") & (t.pass_type == "forward_backward") & (t["mask"] == "noncausal")].sort_values("N")
            ax[0, 0].plot(t.N, t.speedup, ls, color=COL[m], marker=MK[m], ms=3, lw=1, mfc=COL[m] if ls == "-" else "none", label=f"{LABEL[m]}" if ls == "-" else None)
            rows.append(t.assign(session=tag, backend=m))
    pd.concat(rows).to_csv(tab / "rq6_sdpa_vs_official_both_sessions.csv", index=False)
    ax[0, 0].axhline(1, color="k", lw=0.7)
    ax[0, 0].set_xscale("log", base=2)
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xlabel("sequence length N")
    ax[0, 0].set_ylabel("backend time / official FA2 time")
    ax[0, 0].set_title("(a) A100: PyTorch backends vs official FA2 (dashed: earlier)", fontsize=6.8)
    ax[0, 0].legend(frameon=False, fontsize=5.5)
    # (b) H100: FA3 over the library backends
    rows = []
    for m, lab, c in (("sdpa_flash", "SDPA flash", "tab:green"), ("sdpa_cudnn", "cuDNN SDPA", "tab:cyan"), ("flash_attn", "official FA2", "black")):
        t = analysis.speedups(H[H.method.isin([m, "flash_attn_v3"])], baseline=m)
        t = t[(t.method == "flash_attn_v3") & (t.pass_type == "forward_backward") & (t["mask"] == "noncausal")].sort_values("N")
        ax[0, 1].plot(t.N, t.speedup, color=c, marker="o", ms=3, lw=1, label=lab)
        ax[0, 1].fill_between(t.N, t.ci_lo, t.ci_hi, color=c, alpha=0.15, lw=0)
        rows.append(t.assign(backend=m))
    pd.concat(rows).to_csv(tab / "rq6_FA3_over_backends_H100.csv", index=False)
    ax[0, 1].axhline(1, color="k", lw=0.7)
    ax[0, 1].set_xscale("log", base=2)
    ax[0, 1].set_xlabel("sequence length N")
    ax[0, 1].set_ylabel("FA3 faster by (x)")
    ax[0, 1].set_title("(b) H100: FA3 over what PyTorch ships", fontsize=7.5)
    ax[0, 1].legend(frameon=False, fontsize=5.5)
    # (c) fp16 vs bf16 (earlier session)
    q = pd.read_csv(tab / "prev_precision_fp16_vs_bf16.csv")
    for m, c, mk in (("flash_attn", "black", "o"), ("triton_fa2", "tab:green", "s")):
        for pt, ls in (("forward", "-"), ("forward_backward", "--")):
            g = q[(q.method == m) & (q.pass_type == pt)].sort_values("N")
            ax[1, 0].plot(g.N, g.time_fp16_over_bf16, ls, color=c, marker=mk, ms=3, lw=1, label=f"time, {'official' if m == 'flash_attn' else 'Triton'} FA2, {pt.replace('_', '+')}")
    g = q[(q.method == "flash_attn") & (q.pass_type == "forward")].dropna(subset=["error_fp16_over_bf16"]).sort_values("N")
    ax[1, 0].plot(g.N, g.error_fp16_over_bf16, ":", color="tab:red", marker="^", ms=3, label="error, official FA2, forward")
    ax[1, 0].axhline(1, color="k", lw=0.6)
    ax[1, 0].set_xscale("log", base=2)
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_ylim(0.05, 2)
    ax[1, 0].set_xlabel("sequence length N")
    ax[1, 0].set_ylabel("fp16 / bf16")
    ax[1, 0].set_title("(c) precision (earlier session, 128 heads)", fontsize=7.5)
    ax[1, 0].legend(frameon=False, fontsize=4.8, loc="center right")
    # (d) reproducibility: rerun / main run for FA2 and SDPA flash, by pass type
    dr = pd.read_csv(tab / "drift_repro_check.csv")
    dr = dr[dr["mask"] == "noncausal"]
    for m, c, mk in (("flash_attn", "black", "o"), ("sdpa_flash", "tab:green", "D")):
        for pt, ls in (("forward", "-"), ("forward_backward", "--"), ("backward", ":")):
            g = dr[(dr.method == m) & (dr.pass_type == pt)].sort_values("N")
            ax[1, 1].plot(g.N, g.repeat_over_S1, ls, color=c, marker=mk, ms=3, lw=1, label=f"{LABEL[m]}, {pt.replace('_', '+')}")
    ax[1, 1].axhspan(0.97, 1.03, color="gray", alpha=0.18, lw=0)
    ax[1, 1].axhline(1, color="k", lw=0.6)
    ax[1, 1].set_xscale("log", base=2)
    ax[1, 1].set_xlabel("sequence length N")
    ax[1, 1].set_ylabel("late rerun / main run")
    ax[1, 1].set_title("(d) reproducibility inside one session (A100)", fontsize=7.5)
    ax[1, 1].legend(frameon=False, fontsize=4.8, ncol=2, loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq6.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- RQ2 heads
def fig_rq2_heads(root, out, tab):
    """Tiling, Rabe-Staats gap and PyTorch-naive-over-official ratios at 8 and 128 heads (same session, same Triton stage design)."""
    h8 = analysis.summarize(stage(root, "rq2_h8"))
    h128 = analysis.summarize(stage(root, "rq2_h128"))
    s1 = analysis.summarize(stage(root, "rq1_S1"))
    rows = []
    for heads, s in ((8, h8), (128, h128)):
        for (mask, pt), g in s.groupby(["mask", "pass_type"]):
            v = g.pivot_table(index="N", columns="method", values="median")
            for n in v.index:
                r = dict(heads=heads, mask=mask, pass_type=pt, N=n)
                if {"triton_naive", "triton_fa2"} <= set(v.columns):
                    r["tiling_triton_naive_over_triton_fa2"] = v.loc[n, "triton_naive"] / v.loc[n, "triton_fa2"]
                if {"triton_rabe_staats", "triton_fa2"} <= set(v.columns):
                    r["triton_rabe_staats_over_triton_fa2"] = v.loc[n, "triton_rabe_staats"] / v.loc[n, "triton_fa2"]
                rows.append(r)
    R = pd.DataFrame(rows)
    # PyTorch naive over official FA2: 8 heads from the S1 stage, 128 heads from the rq2_h128 stage
    for heads, s in ((8, s1), (128, h128)):
        for (mask, pt), g in s.groupby(["mask", "pass_type"]):
            v = g.pivot_table(index="N", columns="method", values="median")
            if {"naive", "flash_attn"} <= set(v.columns):
                for n in v.index:
                    m = (R.heads == heads) & (R["mask"] == mask) & (R.pass_type == pt) & (R.N == n)
                    val = v.loc[n, "naive"] / v.loc[n, "flash_attn"]
                    if m.any():
                        R.loc[m, "pytorch_naive_over_official_fa2"] = val
                    else:
                        R = pd.concat([R, pd.DataFrame([dict(heads=heads, mask=mask, pass_type=pt, N=n, pytorch_naive_over_official_fa2=val)])], ignore_index=True)
    R.to_csv(tab / "rq2_ratios_by_heads.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.4))
    for a, pt, ttl in zip(ax, ("forward", "backward", "forward_backward"), ("(a) forward", "(b) backward", "(c) forward+backward")):
        for heads, ls, c in ((128, "-", "tab:blue"), (8, "--", "tab:red")):
            g = R[(R.heads == heads) & (R["mask"] == "noncausal") & (R.pass_type == pt)].dropna(subset=["tiling_triton_naive_over_triton_fa2"]).sort_values("N")
            a.plot(g.N, g.tiling_triton_naive_over_triton_fa2, ls, color=c, marker="o", ms=3, lw=1, mfc=c if ls == "-" else "none", label=f"{heads} heads")
        a.axhline(1, color="k", lw=0.7)
        a.set_xscale("log", base=2)
        a.set_xlabel("sequence length N")
        a.set_title(f"{ttl}: Triton naive / Triton FA2", fontsize=7.5)
    ax[0].set_ylabel("tiling ratio (x), non-causal")
    ax[0].legend(frameon=False, fontsize=6)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq2_heads.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/a100-session-2026-11-28")
    ap.add_argument("--h100", default="data/raw/h100-session-2026-11-29")
    ap.add_argument("--old", default="data/raw/a100-session-2026-11-14/final/bench")
    ap.add_argument("--mirror", default="data/raw/a100-session-2026-11-14/final-mirror/bench")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--tables", default="results_tables")
    a = ap.parse_args()
    root, h, old, mirror = Path(a.root), Path(a.h100), Path(a.old), Path(a.mirror)
    out, tab = Path(a.out) / "figures", Path(a.tables)
    fig_rq2_heads(root, out, tab)
    fig_rq1_sessions(root, old, out, tab)
    fig_rq2_sessions(root, old, mirror, out, tab)
    fig_rq3_sessions(root, old, out, tab)
    fig_rq4_sessions(root, old, out, tab)
    fig_rq6(root, h, old, out, tab)
    print("ok")


if __name__ == "__main__":
    main()


