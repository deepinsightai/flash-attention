"""Figure and tables that reuse the earlier A100 session (2026-11-14) next to the new one (2026-11-28).

# AI-assisted: whole script.

    python -m scripts.paper_figures_prev --old data/raw/a100-session-2026-11-14/final/bench --root data/raw/a100-session-2026-11-28 --out paper --tables results_tables

Uses only what the new session lacks or what can be replicated:
  (a) replication: the same speedups measured in both sessions (each ratio is inside one session),
  (b) HBM traffic against N (Nsight, 8 heads, causal; the new session profiled only N=2048 and 8192),
  (c) fp16 against bf16 speed and error (the new session ran BF16 only).
The sessions ran different code (0f72783 vs 0673d0d) and different instances, so absolute times are never divided across sessions.
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.paper_figures import stage  # noqa: E402
from study import analysis  # noqa: E402


def old_runs(old: Path, name: str) -> pd.DataFrame:
    return analysis.normalize(pd.read_csv(glob.glob(str(old / name / "*" / "runs.csv"))[0]))


def replication(old: Path, root: Path, tab: Path):
    new = stage(root, "rq1_S1")
    prev = old_runs(old, "results_primary")
    rows = []
    for b in ("naive", "sdpa_efficient", "sdpa_math", "rabe_staats", "performer", "linformer"):
        for tag, d in (("2026-11-14", prev), ("2026-11-28", new)):
            t = analysis.speedups(d[d.method.isin([b, "flash_attn"])], baseline=b)
            t = t[(t.method == "flash_attn") & (t.pass_type == "forward_backward") & t.N.isin([4096, 16384, 65536])]
            rows.append(t.assign(session=tag, baseline=b))
    R = pd.concat(rows)
    R.to_csv(tab / "prev_replication_FA2_speedups.csv", index=False)
    # the 2026-11-14 causal Performer used the slicing implementation (about 20x slower); the new run uses the torch.split fix
    R = R[~((R.baseline == "performer") & (R["mask"] == "causal"))]
    P = R.pivot_table(index=["baseline", "mask", "N"], columns="session", values="speedup").dropna().reset_index()
    P["rel_diff"] = P["2026-11-28"] / P["2026-11-14"] - 1
    P.to_csv(tab / "prev_replication_pairs.csv", index=False)
    return P


def traffic(old: Path, tab: Path):
    rows = []
    for f in sorted((old / "closeout" / "ncu").glob("ncu_summary_N*.txt")):
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"TOTAL (\S+) (fwd|bwd) N=(\d+)\s+read_MB ([\d.]+)\s+write_MB ([\d.]+)\s+gpu_time_us ([\d.]+)", ln)
            if m:
                rows.append(dict(method=m[1], pass_=m[2], N=int(m[3]), GB=(float(m[4]) + float(m[5])) / 1e3, us=float(m[6])))
    T = pd.DataFrame(rows)
    T.to_csv(tab / "prev_nsight_traffic_vs_N.csv", index=False)
    sl = []
    for (m, p), g in T.groupby(["method", "pass_"]):
        g = g.sort_values("N")
        if len(g) >= 3:
            k = np.polyfit(np.log(g.N), np.log(g.GB), 1)[0]
            sl.append(dict(method=m, pass_=p, slope=k, n_points=len(g)))
    pd.DataFrame(sl).to_csv(tab / "prev_nsight_traffic_slopes.csv", index=False)
    return T


def precision(old: Path, tab: Path):
    d = old_runs(old, "results_rq2")
    d = d[d.method.isin(["flash_attn", "triton_fa2"]) & (d["mask"] == "noncausal")]
    s = d.groupby(["method", "precision", "pass_type", "N"]).agg(ms=("runtime_ms", "median"), err=("numerical_error", "median")).reset_index()
    p = s.pivot_table(index=["method", "pass_type", "N"], columns="precision", values=["ms", "err"])
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    p = p.reset_index()
    p["time_fp16_over_bf16"] = p.ms_FP16 / p.ms_BF16
    p["error_fp16_over_bf16"] = p.err_FP16 / p.err_BF16
    p.to_csv(tab / "prev_precision_fp16_vs_bf16.csv", index=False)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="data/raw/a100-session-2026-11-14/final/bench")
    ap.add_argument("--root", default="data/raw/a100-session-2026-11-28")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--tables", default="results_tables")
    a = ap.parse_args()
    old, root, out, tab = Path(a.old), Path(a.root), Path(a.out) / "figures", Path(a.tables)
    out.mkdir(parents=True, exist_ok=True)
    P = replication(old, root, tab)
    T = traffic(old, tab)
    Q = precision(old, tab)
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.4))
    cm = {"naive": "tab:red", "sdpa_efficient": "tab:olive", "sdpa_math": "tab:orange", "rabe_staats": "tab:brown", "performer": "tab:purple", "linformer": "tab:pink"}
    for b, c in cm.items():
        q = P[P.baseline == b]
        ax[0].scatter(q["2026-11-28"], q["2026-11-14"], color=c, s=14, marker="o", label=b.replace("sdpa_efficient", "mem-efficient").replace("sdpa_math", "SDPA math").replace("_", "-"))
    lim = [0.01, 80]
    ax[0].plot(lim, lim, color="k", lw=0.7)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("FA2 speedup, session 2026-11-28")
    ax[0].set_ylabel("same ratio, session 2026-11-14")
    ax[0].set_title("(a) two sessions agree", fontsize=8)
    ax[0].legend(frameon=False, fontsize=5, loc="upper left")
    col = {"triton_naive": "tab:blue", "triton_rabe_staats": "tab:purple", "triton_fa1": "tab:red", "triton_fa2": "tab:green", "flash_attn": "black"}
    nm = {"triton_naive": "Triton naive", "triton_rabe_staats": "Triton Rabe-Staats", "triton_fa1": "Triton FA1", "triton_fa2": "Triton FA2", "flash_attn": "official FA2"}
    for m, c in col.items():
        g = T[(T.method == m) & (T.pass_ == "fwd")].sort_values("N")
        if len(g):
            ax[1].plot(g.N, g.GB, color=c, marker="o", ms=3, lw=1, label=nm[m])
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("HBM traffic, forward (GB)")
    ax[1].set_title("(b) traffic against N (8 heads, causal)", fontsize=8)
    ax[1].legend(frameon=False, fontsize=5.5)
    for m, c, mk in (("flash_attn", "black", "o"), ("triton_fa2", "tab:green", "s")):
        for pt, ls in (("forward", "-"), ("forward_backward", "--")):
            g = Q[(Q.method == m) & (Q.pass_type == pt)].sort_values("N")
            ax[2].plot(g.N, g.time_fp16_over_bf16, ls, color=c, marker=mk, ms=3, lw=1, label=f"time, {nm[m]}, {pt.replace('_', '+')}")
    g = Q[(Q.method == "flash_attn") & (Q.pass_type == "forward")].sort_values("N")
    ax[2].plot(g.N, g.error_fp16_over_bf16, ":", color="tab:red", marker="^", ms=3, lw=1.2, label="error, official FA2, forward")
    ax[2].axhline(1, color="k", lw=0.6)
    ax[2].set_xscale("log", base=2)
    ax[2].set_yscale("log")
    ax[2].set_ylim(0.05, 2)
    ax[2].set_xlabel("sequence length N")
    ax[2].set_ylabel("fp16 / bf16")
    ax[2].set_title("(c) fp16: same speed, lower error", fontsize=8)
    ax[2].legend(frameon=False, fontsize=4.8, loc="center right")
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_prev.pdf")
    plt.close(fig)
    # RQ2 figure: HBM traffic against N for forward and backward (earlier session, 8 heads, causal)
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
    for a, pas, ttl in ((ax[0], "fwd", "(a) forward"), (ax[1], "bwd", "(b) backward")):
        for m, c in col.items():
            g = T[(T.method == m) & (T.pass_ == pas)].sort_values("N")
            if len(g):
                k = np.polyfit(np.log(g.N), np.log(g.GB), 1)[0]
                a.plot(g.N, g.GB, color=c, marker="o", ms=3, lw=1, label=f"{nm[m]} (slope {k:.2f})")
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.set_xlabel("sequence length N")
        a.set_ylabel("HBM traffic per call (GB)")
        a.set_title(f"{ttl}: Nsight, earlier session, 8 heads, causal", fontsize=7)
        a.legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_rq2_traffic.pdf")
    plt.close(fig)
    print(P.groupby("baseline").rel_diff.agg(["min", "max"]).round(3))
    print(pd.read_csv(tab / "prev_nsight_traffic_slopes.csv").round(2))
    print(Q.groupby(["method", "pass_type"])[["time_fp16_over_bf16", "error_fp16_over_bf16"]].agg(["min", "max"]).round(3))


if __name__ == "__main__":
    main()


