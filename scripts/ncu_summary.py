"""Summarize Nsight Compute CSV exports into one table and plots (RQ2 HBM traffic).

# AI-assisted: whole script.

    python -m scripts.ncu_summary results_ncu

Input: results_ncu/csv/<method>_N<n>_<mask>_<pass>.csv (ncu --csv --page raw --print-units base).
Output: results_ncu/ncu_summary.csv (one row per configuration, summed over every kernel the call
launched) and results_ncu/hbm_bytes_N<n>.png.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

NAME = re.compile(r"^(?P<method>.+)_N(?P<n>\d+)_(?P<mask>noncausal|causal)_(?P<pass>fwd|fwd_bwd)$")


def num(x: str) -> float:
    try:
        return float(x.replace(",", ""))
    except ValueError:
        return 0.0


def read(path: Path) -> dict | None:
    lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith('"')]
    rows = list(csv.DictReader(lines))
    rows = [r for r in rows if r.get("ID", "").strip().isdigit()]  # drop the units row
    if not rows:
        return None
    t = [num(r["gpu__time_duration.sum"]) for r in rows]
    tt = sum(t) or 1.0
    return {
        "kernels": len(rows),
        "dram_read_MB": sum(num(r["dram__bytes_read.sum"]) for r in rows) / 1e6,
        "dram_write_MB": sum(num(r["dram__bytes_write.sum"]) for r in rows) / 1e6,
        "kernel_time_ms": tt / 1e6,
        "dram_bw_pct_of_peak": sum(num(r["dram__throughput.avg.pct_of_peak_sustained_elapsed"]) * w
                                   for r, w in zip(rows, t)) / tt,
        "sm_throughput_pct": sum(num(r["sm__throughput.avg.pct_of_peak_sustained_elapsed"]) * w
                                 for r, w in zip(rows, t)) / tt,
    }


def main(out_dir: str):
    out = Path(out_dir)
    records = []
    for f in sorted((out / "csv").glob("*.csv")):
        m = NAME.match(f.stem)
        s = read(f) if m else None
        if s:
            s["dram_total_MB"] = s["dram_read_MB"] + s["dram_write_MB"]
            records.append({"method": m["method"], "N": int(m["n"]), "mask": m["mask"], "pass": m["pass"], **s})
    cols = ["method", "N", "mask", "pass", "kernels", "dram_read_MB", "dram_write_MB", "dram_total_MB",
            "kernel_time_ms", "dram_bw_pct_of_peak", "sm_throughput_pct"]
    with (out / "ncu_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({c: (round(r[c], 3) if isinstance(r[c], float) else r[c]) for c in cols})
    print(f"{'method':20s} {'N':>6s} {'mask':9s} {'pass':8s} {'kernels':>7s} {'HBM MB':>10s} {'time ms':>9s} {'BW %':>6s}")
    for r in records:
        print(f"{r['method']:20s} {r['N']:6d} {r['mask']:9s} {r['pass']:8s} {r['kernels']:7d} "
              f"{r['dram_total_MB']:10.1f} {r['kernel_time_ms']:9.3f} {r['dram_bw_pct_of_peak']:6.1f}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for n in sorted({r["N"] for r in records}):
        sub = [r for r in records if r["N"] == n]
        conds = [("noncausal", "fwd"), ("causal", "fwd"), ("noncausal", "fwd_bwd"), ("causal", "fwd_bwd")]
        methods = sorted({r["method"] for r in sub})
        fig, ax = plt.subplots(figsize=(9, 4.5))
        width = 0.8 / max(len(methods), 1)
        for i, meth in enumerate(methods):
            vals = [next((r["dram_total_MB"] for r in sub if r["method"] == meth and (r["mask"], r["pass"]) == c), 0)
                    for c in conds]
            ax.bar([j + i * width for j in range(len(conds))], vals, width, label=meth)
        ax.set_xticks([j + width * (len(methods) - 1) / 2 for j in range(len(conds))])
        ax.set_xticklabels([f"{m}\n{p}" for m, p in conds])
        ax.set_yscale("log")
        ax.set_ylabel("HBM traffic (MB, read + write)")
        ax.set_title(f"Measured HBM traffic per call, A100, N = {n}, 128 heads, d = 128, BF16")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", which="both", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / f"hbm_bytes_N{n}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_ncu")
