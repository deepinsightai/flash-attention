"""CSV export. The first block of columns is exactly what analysis/benchmark_analysis.py requires;
the rest are extra metadata. OOM and failed configurations go to separate files because the
analysis script rejects rows with missing runtimes."""

from __future__ import annotations

import csv
from pathlib import Path

REQUIRED_COLUMNS = [
    "method", "gpu", "precision", "mask", "pass_type", "N", "batch_size", "head_dim",
    "repeat", "runtime_ms", "peak_memory_mb",
]
EXTRA_COLUMNS = [
    "heads", "numerical_error", "max_abs_error", "gpu_mem_gb", "compute_capability", "sm_count",
    "torch_version", "cuda_version", "triton_version", "driver_version", "git_commit",
    "timestamp_utc", "seed", "warmup",
    # AI-assisted: added for the lineage and consolidated sessions
    "input_scale", "error_method",
    # GPU state at the end of the configuration (bench/clocks.py)
    "sm_clock_mhz", "gpu_temp_c", "power_w", "throttle_reasons",
]
RUN_COLUMNS = REQUIRED_COLUMNS + EXTRA_COLUMNS
OOM_COLUMNS = ["method", "gpu", "precision", "mask", "pass_type", "N", "batch_size", "head_dim", "heads",
                "input_scale", "timestamp_utc"]
FAIL_COLUMNS = OOM_COLUMNS + ["error"]

# AI-assisted: `heads` and `input_scale` are part of a configuration's identity. Without them,
# B=1,H=8 and B=1,H=128 at the same d looked identical, so a resumed sweep silently skipped the second.
CONFIG_KEYS = ["method", "gpu", "precision", "mask", "pass_type", "N", "batch_size", "head_dim", "heads",
               "input_scale"]
_DEFAULTS = {"input_scale": "1.0"}  # assumed for CSVs written before the column existed


def append_rows(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="raise")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def completed_configs(path: Path) -> set[tuple]:
    """Configurations already in a runs CSV, so an interrupted sweep (e.g. a dropped Colab
    session) can resume without producing duplicate rows."""
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {config_id(row) for row in csv.DictReader(f)}


def config_id(row: dict) -> tuple:
    return tuple(str(row.get(k) or _DEFAULTS.get(k, "")) for k in CONFIG_KEYS)
