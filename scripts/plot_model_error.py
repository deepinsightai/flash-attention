"""Error of the analytical model (scripts/plot_expected.py) against the A100 measurements.

    python -m scripts.plot_model_error --tables results/a100-lambda/tables --out results/a100-lambda/expected

For every measured (method, mask, pass, N) the model is evaluated at the same shape and the ratio
    model / measured
is plotted: 1 = exact, above 1 = the model is too slow / too big, below 1 = too fast / too small.
The shaded band marks a factor of 2. A flat line away from 1 means a wrong constant (an efficiency
assumption); a line that slopes with N means a wrong scaling law.

Writes err1_primary_runtime.png, err2_primary_memory.png, err5_rq2_runtime.png, err7_rq2_memory.png
and model_error.csv. Medians over the 10 repeats are used for the measurements.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.plot_a100 import MASKS, PASSES, STYLE
from scripts.plot_expected import MODELS

SETS = {
    "primary": dict(file="primary_medians.csv", heads=8, methods=["naive", "sdpa_math", "rabe_staats", "performer", "linformer",
                                                                    "sdpa_efficient", "sdpa_flash", "flash_attn"]),
    "rq2": dict(file="rq2_medians.csv", heads=128, methods=["triton_naive", "triton_rabe_staats", "triton_fa1", "triton_fa2",
                                                             "flash_attn_v1", "flash_attn"]),
}


def collect(tables: Path) -> pd.DataFrame:
    rows = []
    for name, s in SETS.items():
        df = pd.read_csv(tables / s["file"])
        df = df[df.precision == "BF16"]
        for _, r in df[df.method.isin(s["methods"])].iterrows():
            res = MODELS[r.method](int(r.N), s["heads"], 128, r["mask"] == "causal", r.pass_type == "forward_backward")
            if res is None:
                continue
            rows.append(dict(set=name, method=r.method, mask=r["mask"], pass_type=r.pass_type, N=int(r.N),
                             model_ms=res[0], meas_ms=r.runtime_ms_median, model_mb=res[1], meas_mb=r.peak_memory_mb))
    d = pd.DataFrame(rows)
    d["runtime_ratio"] = d.model_ms / d.meas_ms
    d["memory_ratio"] = d.model_mb / d.meas_mb
    return d


def plot(d, setname, col, title, path):
    s = SETS[setname]
    x = d[d["set"] == setname]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    for i, pt in enumerate(PASSES):
        for j, mk in enumerate(MASKS):
            ax = axes[i, j]
            ax.axhspan(0.5, 2.0, color="0.85", zorder=0)
            ax.axhline(1.0, color="k", lw=1)
            for m in s["methods"]:
                y = x[(x.method == m) & (x["mask"] == mk) & (x.pass_type == pt)].sort_values("N")
                y = y[np.isfinite(y[col]) & (y[col] > 0)]
                if y.empty:
                    continue
                label, color, ls, marker = STYLE[m]
                ax.plot(y.N, y[col], ls, color=color, marker=marker, ms=4, lw=1.4, label=label)
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_title(f"{pt.replace('_', ' + ')}, {mk}", fontsize=10)
            ax.set_xlabel("sequence length N"); ax.grid(True, which="both", alpha=0.3)
            if j == 0:
                ax.set_ylabel("model / measured")
    axes[0, 0].legend(fontsize=7.5, loc="best")
    fig.suptitle(f"{title}\n1 = model matches, shaded = within 2x. Above 1: model too slow/large. Below 1: too fast/small", fontsize=10.5)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig); print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, default=Path("results/a100-lambda/tables"))
    ap.add_argument("--out", type=Path, default=Path("results/a100-lambda/expected"))
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    d = collect(a.tables)
    d.round(4).to_csv(a.out / "model_error.csv", index=False)
    plot(d, "primary", "runtime_ratio", "Model error, primary runtime (fig 1): expected / measured", a.out / "err1_primary_runtime.png")
    plot(d, "primary", "memory_ratio", "Model error, primary memory (fig 2): expected / measured", a.out / "err2_primary_memory.png")
    plot(d, "rq2", "runtime_ratio", "Model error, Triton vs CUDA runtime (fig 5): expected / measured", a.out / "err5_rq2_runtime.png")
    plot(d, "rq2", "memory_ratio", "Model error, Triton vs CUDA memory (fig 7): expected / measured", a.out / "err7_rq2_memory.png")
    for col in ("runtime_ratio", "memory_ratio"):
        lg = np.abs(np.log2(d[col].replace([np.inf, 0], np.nan).dropna()))
        print(f"{col}: median |error| = {2 ** lg.median():.2f}x, within 2x: {100 * (lg <= 1).mean():.0f}% of {len(lg)} points")


if __name__ == "__main__":
    main()
