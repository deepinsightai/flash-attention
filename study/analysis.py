"""Our analysis of benchmark CSVs: audit, median and spread, matched speedups with bootstrap intervals, scaling fits.

# AI-assisted: whole module. Written independently of `analysis/benchmark_analysis.py`.

    python -m study.analysis results/a100/ rq1_S1/*/runs.csv --baseline naive --out analysis_out

Design points that differ from a one-shape analysis:
  * A configuration is identified by ALL of: gpu, precision, mask, pass_type, batch, heads, head_dim, input_scale.
    Two runs that differ only in `heads` are different configurations (B=1,H=8 vs B=1,H=128 at the same d).
  * Speedup = median(baseline runtime) / median(method runtime), matched on every identity column. A 95%
    bootstrap interval comes from resampling the repeats of both methods (fixed seed, 2000 resamples).
  * Scaling slope = OLS fit of log(median runtime) on log(N) over a chosen N range, with its standard error.
    It is an empirical exponent for that range, not a proof of asymptotic complexity.
  * The audit enforces the course requirements: at least 5 repeats per configuration, at least 4 input sizes
    per series, median reported with a spread (IQR and min to max), one GPU model per comparison.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["gpu", "precision", "mask", "pass_type", "batch_size", "heads", "head_dim", "input_scale"]
SERIES_COLS = ["method"] + ID_COLS
REQUIRED = ["method", "gpu", "precision", "mask", "pass_type", "N", "batch_size", "head_dim", "repeat",
            "runtime_ms", "peak_memory_mb"]
MIN_REPEATS, MIN_SIZES = 5, 4


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Add the identity columns older CSVs lack (heads unknown -> NaN, input_scale -> 1.0)."""
    df = df.copy()
    if "heads" not in df.columns:
        df["heads"] = np.nan
    if "input_scale" not in df.columns:
        df["input_scale"] = 1.0
    df["input_scale"] = df["input_scale"].fillna(1.0)
    return df


def load(paths: list[str]) -> pd.DataFrame:
    files: list[str] = []
    for p in paths:
        pp = Path(p)
        files += [str(f) for f in pp.rglob("runs.csv")] if pp.is_dir() else sorted(glob.glob(p))
    if not files:
        raise FileNotFoundError(f"no runs.csv found for {paths}")
    df = pd.concat([pd.read_csv(f).assign(source=f) for f in files], ignore_index=True)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    return normalize(df)


def audit(df: pd.DataFrame) -> list[str]:
    """Problems that would invalidate a claim. Empty list means the data meets the course requirements."""
    df = normalize(df)
    out = []
    if (df.runtime_ms <= 0).any() or df.runtime_ms.isna().any():
        out.append("non-positive or missing runtimes")
    dup = df.duplicated(SERIES_COLS + ["N", "repeat"], keep=False)
    if dup.any():
        out.append(f"{int(dup.sum())} rows share (series, N, repeat): reruns mixed into one file?")
    reps = df.groupby(SERIES_COLS + ["N"], dropna=False).repeat.nunique()
    if (reps < MIN_REPEATS).any():
        out.append(f"{int((reps < MIN_REPEATS).sum())} configurations have fewer than {MIN_REPEATS} repeats")
    sizes = df.groupby(SERIES_COLS, dropna=False).N.nunique()
    if (sizes < MIN_SIZES).any():
        out.append(f"{int((sizes < MIN_SIZES).sum())} series have fewer than {MIN_SIZES} input sizes (cannot fit a scaling curve)")
    for ident, g in df.groupby(["mask", "pass_type", "batch_size", "heads", "head_dim", "input_scale"], dropna=False):
        if g.gpu.nunique() > 1:
            out.append(f"{ident}: more than one GPU model in one comparison: {sorted(g.gpu.unique())}")
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize(df)
    g = df.groupby(SERIES_COLS + ["N"], dropna=False)
    s = g.runtime_ms.agg(median="median", min="min", max="max", n="count",
                         q1=lambda x: x.quantile(0.25), q3=lambda x: x.quantile(0.75)).reset_index()
    s["iqr"] = s.q3 - s.q1
    s["peak_memory_mb"] = g.peak_memory_mb.median().values
    return s


def _boot_ratio(a: np.ndarray, b: np.ndarray, rng, n_boot=2000):
    """Median(a)/median(b) with a 95% percentile interval from resampling both samples."""
    ia = rng.integers(0, len(a), (n_boot, len(a)))
    ib = rng.integers(0, len(b), (n_boot, len(b)))
    r = np.median(a[ia], axis=1) / np.median(b[ib], axis=1)
    return np.median(a) / np.median(b), *np.percentile(r, [2.5, 97.5])


def speedups(df: pd.DataFrame, baseline: str, seed: int = 0) -> pd.DataFrame:
    """Speedup of every method over `baseline` at every matching configuration and N."""
    df = normalize(df)
    rng = np.random.default_rng(seed)
    keys = ID_COLS + ["N"]
    base = {k: g.runtime_ms.to_numpy() for k, g in df[df.method == baseline].groupby(keys, dropna=False)}
    rows = []
    for (m, *k), g in df[df.method != baseline].groupby(["method"] + keys, dropna=False):
        key = tuple(k)
        if key in base:
            r, lo, hi = _boot_ratio(base[key], g.runtime_ms.to_numpy(), rng)
            rows.append(dict(zip(["method"] + keys, [m, *k]), baseline=baseline, speedup=r, ci_lo=lo, ci_hi=hi,
                             n_base=len(base[key]), n_method=len(g)))
    return pd.DataFrame(rows)


def slopes(summary: pd.DataFrame, n_min: int = 4096) -> pd.DataFrame:
    """Log-log OLS slope of median runtime against N for N >= n_min, with standard error."""
    rows = []
    for key, g in summary[summary.N >= n_min].groupby(SERIES_COLS, dropna=False):
        if g.N.nunique() < 3:
            continue
        x, y = np.log(g.N.to_numpy(float)), np.log(g["median"].to_numpy())
        A = np.vstack([x, np.ones_like(x)]).T
        coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        dof = len(x) - 2
        se = np.sqrt((res[0] / dof) / ((x - x.mean()) ** 2).sum()) if dof > 0 and len(res) else np.nan
        rows.append(dict(zip(SERIES_COLS, key), slope=coef[0], se=se, n_points=len(x), n_min=n_min))
    return pd.DataFrame(rows)


def plot_runtime(summary: pd.DataFrame, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for key, g in summary.groupby(["gpu", "mask", "pass_type", "batch_size", "heads", "head_dim", "input_scale"], dropna=False):
        fig, ax = plt.subplots(figsize=(6, 4))
        for m, s in g.groupby("method"):
            s = s.sort_values("N")
            ax.plot(s.N, s["median"], marker="o", ms=3, label=m)
            ax.fill_between(s.N, s.q1, s.q3, alpha=0.2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("sequence length N")
        ax.set_ylabel("runtime (ms), median with IQR band")
        ax.set_title(f"{key[1]}, {key[2]}, B={key[3]} H={key[4]} d={key[5]}", fontsize=9)
        ax.legend(fontsize=7)
        name = out / ("runtime_" + "_".join(str(x) for x in key[1:]).replace(" ", "") + ".png")
        fig.tight_layout()
        fig.savefig(name, dpi=150)
        plt.close(fig)
        paths.append(name)
    return paths


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="runs.csv files, globs or directories")
    p.add_argument("--baseline", default="naive")
    p.add_argument("--out", default="analysis_out")
    p.add_argument("--n-min-slope", type=int, default=4096)
    p.add_argument("--plots", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(a.paths)
    problems = audit(df)
    (out / "audit.txt").write_text("\n".join(problems) if problems else "OK: meets course requirements\n")
    summ = summarize(df)
    summ.to_csv(out / "summary.csv", index=False)
    speedups(df, a.baseline).to_csv(out / "speedups.csv", index=False)
    slopes(summ, a.n_min_slope).to_csv(out / "slopes.csv", index=False)
    if a.plots:
        plot_runtime(summ, out)
    print(f"{len(df)} rows, {len(summ)} configurations. Audit: {'; '.join(problems) if problems else 'OK'}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
