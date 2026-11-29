"""Print the key tables from one A100 session (primary study + RQ2 calibration).

# AI-assisted: whole script.

    python -m scripts.review_results <bench-dir-with-results_*>
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def load(d: Path):
    runs = pd.concat([pd.read_csv(f) for f in d.glob("*/runs.csv")], ignore_index=True) if list(d.glob("*/runs.csv")) else pd.DataFrame()
    oom = pd.concat([pd.read_csv(f) for f in d.glob("*/oom.csv")], ignore_index=True) if list(d.glob("*/oom.csv")) else pd.DataFrame()
    fail = pd.concat([pd.read_csv(f) for f in d.glob("*/failures.csv")], ignore_index=True) if list(d.glob("*/failures.csv")) else pd.DataFrame()
    return runs, oom, fail


def med(runs):
    g = runs.groupby(["method", "precision", "mask", "pass_type", "N"])
    return g.agg(ms=("runtime_ms", "median"),
                 q1=("runtime_ms", lambda x: x.quantile(.25)), q3=("runtime_ms", lambda x: x.quantile(.75)),
                 mem_mb=("peak_memory_mb", "median"), err=("numerical_error", "first"), n=("runtime_ms", "size")).reset_index()


def slopes(m, min_n):
    """Least-squares slope of log(median) vs log(N) over N >= min_n, per method/mask/pass."""
    import numpy as np

    out = []
    for (meth, mask, pas), g in m[m.N >= min_n].groupby(["method", "mask", "pass_type"]):
        g = g.dropna(subset=["ms"]).sort_values("N")
        if g.N.nunique() < 3:
            continue
        rt = np.polyfit(np.log(g.N), np.log(g.ms), 1)[0]
        mem = np.polyfit(np.log(g.N), np.log(g.mem_mb.clip(lower=1e-3)), 1)[0]
        out.append({"method": meth, "mask": mask, "pass": pas, "runtime_exp": round(rt, 2),
                    "memory_exp": round(mem, 2), "N_range": f"{g.N.min()}-{g.N.max()}"})
    return pd.DataFrame(out).pivot_table(index="method", columns=["mask", "pass"],
                                         values=["runtime_exp", "memory_exp"], aggfunc="first")


def pivot(m, value, mask, pas, prec="BF16", order=None):
    s = m[(m["mask"] == mask) & (m.pass_type == pas) & (m.precision == prec)]
    t = s.pivot(index="N", columns="method", values=value)
    return t[[c for c in (order or t.columns) if c in t.columns]]


def main(root: str):
    root = Path(root)
    print("=" * 100, "\nPRIMARY STUDY (B=1, H=8, d=128, BF16)")
    runs, oom, fail = load(root / "results_primary")
    m = med(runs)
    print(f"runs {len(runs)}, configs {len(m)}, repeats per config min {m.n.min()}, failures {len(fail)}")
    order = ["naive", "sdpa_math", "rabe_staats", "performer", "linformer", "sdpa_efficient", "sdpa_flash", "flash_attn"]
    for mask in ("noncausal", "causal"):
        for pas in ("forward", "forward_backward"):
            print(f"\n-- median runtime (ms), {mask}, {pas}")
            print(pivot(m, "ms", mask, pas, order=order).round(3).to_string())
    print("\n-- peak extra memory (MB), noncausal, forward_backward")
    print(pivot(m, "mem_mb", "noncausal", "forward_backward", order=order).round(0).to_string())
    print("\n-- max N reached (any repeat finished) per method / mask / pass")
    print(m.groupby(["method", "mask", "pass_type"]).N.max().unstack(["mask", "pass_type"]).to_string())
    print("\n-- OOM first N")
    if len(oom):
        print(oom.groupby(["method", "mask", "pass_type"]).N.min().unstack(["mask", "pass_type"]).to_string())
    print("\n-- speedup of flash_attn over naive / rabe_staats / sdpa_math (noncausal, fwd+bwd)")
    p = pivot(m, "ms", "noncausal", "forward_backward")
    print(pd.DataFrame({b: p[b] / p["flash_attn"] for b in ("naive", "rabe_staats", "sdpa_math", "performer", "linformer")
                        if b in p}).round(2).to_string())
    print("\n-- relative error vs FP64 (N <= 4096), noncausal forward")
    e = m[(m["mask"] == "noncausal") & (m.pass_type == "forward")].pivot(index="N", columns="method", values="err")
    print(e.dropna(how="all").to_string(float_format=lambda x: f"{x:.1e}"))
    sl = root / "results_primary"
    for f in sl.glob("*/analysis/empirical_slopes.csv"):
        s = pd.read_csv(f)
        print("\n-- empirical runtime exponent, ALL N (includes the launch-bound small-N region; misleading)")
        print(s.pivot_table(index="method", columns=["mask", "pass_type"], values="empirical_runtime_exponent").round(2).to_string())
    print("\n-- empirical exponents fitted on N >= 4096 only (runtime and peak memory)")
    print(slopes(m, 4096).to_string())

    acc = list((root / "results_accuracy").glob("*/accuracy.csv"))
    if acc:
        a = pd.read_csv(acc[0])
        print("\n" + "=" * 100, "\nACCURACY vs FP64 (relative Frobenius error), noncausal, N = 4096")
        t = a[(a["mask"] == "noncausal") & (a.N == a.N.max())].pivot(index="label", columns="dist", values="rel_fro")
        print(t.to_string(float_format=lambda x: f"{x:.1e}"))

    print("\n" + "=" * 100, "\nRQ2 CALIBRATION (B=1, H=128, d=128), tuned Triton kernels")
    r2, o2, f2 = load(root / "results_rq2")
    r1, o1, f1 = load(root / "results_rq2_fa1venv")
    m2 = med(pd.concat([r2, r1], ignore_index=True))
    order2 = ["triton_naive", "triton_rabe_staats", "triton_fa1", "flash_attn_v1", "triton_fa2", "tutorial_fa2", "flash_attn"]
    for prec in ("BF16", "FP16"):
        for mask in ("noncausal", "causal"):
            for pas in ("forward", "forward_backward"):
                t = pivot(m2, "ms", mask, pas, prec=prec, order=order2)
                if t.size:
                    print(f"\n-- median runtime (ms), {prec}, {mask}, {pas}")
                    print(t.round(3).to_string())
    print("\n-- RQ2 ratios, BF16 noncausal fwd+bwd: same-stack ladder and engineering gap")
    p = pivot(m2, "ms", "noncausal", "forward_backward")
    cols = {"naive/fa2 (Triton)": ("triton_naive", "triton_fa2"),
            "rabe_staats/fa2 (Triton)": ("triton_rabe_staats", "triton_fa2"),
            "triton_fa2/official FA2": ("triton_fa2", "flash_attn"),
            "triton_fa1/official FA1": ("triton_fa1", "flash_attn_v1"),
            "official FA1/FA2": ("flash_attn_v1", "flash_attn")}
    print(pd.DataFrame({k: p[a] / p[b] for k, (a, b) in cols.items() if a in p and b in p}).round(2).to_string())
    for name, f in (("rq2 failures", f2), ("fa1-venv failures", f1)):
        if len(f):
            print(f"\n-- {name}")
            print(f.assign(error=f.error.str.slice(0, 80))[["method", "precision", "mask", "pass_type", "N", "error"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
