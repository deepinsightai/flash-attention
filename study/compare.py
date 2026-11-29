"""Compare our independent analysis and sparsity results with the teammate's.

# AI-assisted: whole module. The teammate's code is run as a black box (its command line) or its
# published CSVs are read; nothing is imported from it.

    python -m study.compare analysis runs.csv --out compare_out
    python -m study.compare sparsity --ours sparsity_cpu/dropout_summary.csv --theirs her/attention_summary.csv

`analysis`: runs `python -m analysis.benchmark_analysis` and `python -m study.analysis` on the same CSV and
reports the largest relative difference in medians, quartiles and speedups, plus both scaling exponents. Two
implementations that disagree on a median have a bug in one of them; the scaling exponents may legitimately
differ because the fit range is a choice (the teammate's fits all N, ours the N >= 4096 range).

`sparsity`: lines up the two dropout pilots by (length, dropout) and reports the ratio of medians, the speedup
difference, and whether both agree on the direction of the effect. Different hardware changes the absolute
times; the comparison asks whether the conclusion is the same.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as ours

KEY = ["method", "gpu", "precision", "mask", "pass_type", "N", "batch_size", "head_dim"]


def compare_analysis(csv_path: str, out: Path, baseline: str = "naive") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    theirs_dir = out / "theirs"
    subprocess.run([sys.executable, "-m", "analysis.benchmark_analysis", csv_path, "--output", str(theirs_dir),
                    "--baseline", baseline], check=True, capture_output=True)
    df = ours.load([csv_path])
    s_ours = ours.summarize(df)
    sp_ours = ours.speedups(df, baseline)
    s_th = pd.read_csv(theirs_dir / "summary.csv")
    sp_th = pd.read_csv(theirs_dir / "speedups.csv")

    m = s_ours.merge(s_th, on=KEY, how="outer", indicator=True, suffixes=("_o", "_t"))
    both = m[m._merge == "both"]
    rel = lambda a, b: float(np.nanmax(np.abs(a - b) / np.abs(b)))  # noqa: E731
    res = {"configurations_ours_only": int((m._merge == "left_only").sum()),
           "configurations_theirs_only": int((m._merge == "right_only").sum()),
           "configurations_compared": len(both),
           "max_rel_diff_median": rel(both["median"], both.median_runtime_ms),
           "max_rel_diff_q1": rel(both.q1, both.q1_runtime_ms), "max_rel_diff_q3": rel(both.q3, both.q3_runtime_ms)}
    sm = sp_ours.merge(sp_th, on=KEY, how="inner", suffixes=("_o", "_t"))
    res["speedups_compared"] = len(sm)
    res["max_rel_diff_speedup"] = rel(sm.speedup, sm.speedup_vs_naive) if len(sm) else float("nan")

    # scaling exponents: same fit range as the teammate's (all N) and ours (N >= 4096)
    sl_th = pd.read_csv(theirs_dir / "empirical_slopes.csv")
    sl_all = ours.slopes(s_ours, n_min=int(s_ours.N.min()))
    sl_hi = ours.slopes(s_ours, n_min=4096)
    k = ["method", "gpu", "precision", "mask", "pass_type", "batch_size", "head_dim"]
    a = sl_all.merge(sl_th, on=k, suffixes=("_o", "_t"))
    res["max_abs_diff_slope_same_range"] = float(np.abs(a.slope - a.empirical_runtime_exponent).max()) if len(a) else float("nan")
    hi = sl_hi.merge(sl_th, on=k)
    res["median_slope_theirs_all_N"] = float(sl_th.empirical_runtime_exponent.median())
    res["median_slope_ours_N_ge_4096"] = float(hi.slope.median()) if len(hi) else float("nan")
    pd.Series(res).to_csv(out / "analysis_comparison.csv", header=["value"])
    return res


def compare_sparsity(ours_csv: str, theirs_csv: str, out: Path | None = None) -> pd.DataFrame:
    o, t = pd.read_csv(ours_csv), pd.read_csv(theirs_csv)
    m = o.merge(t, on=["length", "dropout"], suffixes=("_ours", "_theirs"))
    m["median_ratio"] = m.median_ms_ours / m.median_ms_theirs
    m["speedup_diff"] = m.speedup_ours - m.speedup_theirs
    m["same_direction"] = (m.speedup_ours < 1) == (m.speedup_theirs < 1)
    cols = ["length", "dropout", "median_ms_ours", "median_ms_theirs", "median_ratio", "speedup_ours",
            "speedup_theirs", "speedup_diff", "same_direction"]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        m[cols].to_csv(out, index=False)
    return m[cols]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    a = sub.add_parser("analysis")
    a.add_argument("csv")
    a.add_argument("--out", default="compare_out")
    s = sub.add_parser("sparsity")
    s.add_argument("--ours", required=True)
    s.add_argument("--theirs", required=True)
    s.add_argument("--out", default=None)
    args = p.parse_args(argv)
    if args.what == "analysis":
        for k, v in compare_analysis(args.csv, Path(args.out)).items():
            print(f"{k:34s} {v}")
    else:
        df = compare_sparsity(args.ours, args.theirs, Path(args.out) if args.out else None)
        print(df.to_string(index=False))
        print(f"\nsame direction in {int(df.same_direction.sum())} of {len(df)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
