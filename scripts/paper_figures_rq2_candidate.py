"""Candidate RQ2 plot: tiling and engineering ratios against N, with 95% bootstrap bands, at 128 and 8 heads.

# AI-assisted: whole script.

    python -m scripts.paper_figures_rq2_candidate

Each ratio is a ratio of medians of 10 timed repeats from one session; the band is a 95% bootstrap interval over those repeats.
Engineering needs the official kernel in the same stage, so it is shown at 128 heads only.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.paper_figures import stage  # noqa: E402
from study import analysis  # noqa: E402

root = Path("data/raw/a100-session-2026-11-28")
tab = Path("results_tables")
rng = np.random.default_rng(0)
d128, d8 = stage(root, "rq2_h128"), stage(root, "rq2_h8")


def curve(d, num, den, pt):
    rows = []
    for n in sorted(d.N.unique()):
        def v(m):
            return d[(d.method == m) & (d["mask"] == "noncausal") & (d.N == n) & (d.pass_type == pt)].runtime_ms.to_numpy()
        a, b = v(num), v(den)
        if len(a) >= 5 and len(b) >= 5:
            r, lo, hi = analysis._boot_ratio(a, b, rng)
            rows.append((n, r, lo, hi))
    return pd.DataFrame(rows, columns=["N", "ratio", "lo", "hi"])


series = [
    ("tiling, forward, 128 heads", d128, "triton_naive", "triton_fa2", "forward", "tab:blue", "-"),
    ("tiling, forward, 8 heads", d8, "triton_naive", "triton_fa2", "forward", "tab:blue", "--"),
    ("tiling, forward+backward, 128 heads", d128, "triton_naive", "triton_fa2", "forward_backward", "tab:red", "-"),
    ("tiling, forward+backward, 8 heads", d8, "triton_naive", "triton_fa2", "forward_backward", "tab:red", "--"),
    ("engineering, forward (128 heads)", d128, "triton_fa2", "flash_attn", "forward", "tab:gray", "-"),
    ("engineering, forward+backward (128 heads)", d128, "triton_fa2", "flash_attn", "forward_backward", "tab:gray", "--"),
]
fig, ax = plt.subplots(figsize=(3.4, 3.1))
out = []
for lab, d, num, den, pt, c, ls in series:
    g = curve(d, num, den, pt)
    ax.plot(g.N, g.ratio, ls, color=c, marker="o", ms=2.5, lw=1, label=lab)
    ax.fill_between(g.N, g.lo, g.hi, color=c, alpha=0.2, lw=0)
    out.append(g.assign(series=lab))
pd.concat(out).to_csv(tab / "rq2_candidate_curves.csv", index=False)
ax.axhline(1, color="k", lw=0.7)
ax.set_xscale("log", base=2)
ax.set_xlabel("sequence length N")
ax.set_ylabel("ratio (x), non-causal")
ax.set_title("RQ2: tiling and engineering against N", fontsize=7)
ax.grid(alpha=0.3, lw=0.4)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=4.8, labelspacing=0.25)
fig.tight_layout(pad=0.35)
fig.savefig("paper/figures/fig_rq2_candidate.pdf", bbox_inches="tight", pad_inches=0.03)
print(pd.concat(out).pivot_table(index="N", columns="series", values="ratio").round(2).to_string())
