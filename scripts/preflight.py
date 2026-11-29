"""Preflight: every method x pass type x mask at a small size, before any long timed run.

# AI-assisted: whole script.

Runs bench.sweep once per method (in the right interpreter: official FA1 needs its own venv) at N = 512 and
N = 4096, shape B=1, H=8, d=128 plus a batch>1 shape, with 2 repeats. Then prints a matrix of what worked and
what failed with its error text, and exits 1 if a REQUIRED method has any failure. Cost: about 5 minutes
and no data kept for the paper (output goes to <out>, separate from the study folders).

Known past failures this is meant to catch early: official FA1 backward (never ran before the A100 close-out),
the FA1 wrapper at batch > 1, cuDNN SDPA on an unsupported GPU/build, FA3 on a non-Hopper GPU.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

from scripts.session import EXACT_LIB, APPROX, REQUIRED, TRITON

PASSES = ["forward", "backward", "forward_backward"]


def run_method(method: str, out: Path, python: list[str], ns: list[int], batch: int, heads: int, head_dim: int, tag: str):
    cmd = python + ["-m", "bench.sweep", "--methods", method, "--n", *map(str, ns), "--batch", str(batch),
                    "--heads", str(heads), "--head-dim", str(head_dim), "--mask", "both", "--pass-type", "all",
                    "--repeats", "2", "--warmup", "1", "--check-error", "--out-dir", str(out / tag)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as e:  # e.g. the FA1 venv was never built
        return 127, f"cannot start {cmd[0]}: {e}"
    return r.returncode, r.stdout[-400:] + r.stderr[-400:]


def wait_for_fa3(max_min: float = 90) -> None:
    """The FA3 source build runs in the background (scripts/hopper_fa3_setup.sh). Wait while it is running."""
    t0 = time.time()
    while (time.time() - t0) / 60 < max_min:
        if subprocess.run([sys.executable, "-c", "import flash_attn_interface"], capture_output=True).returncode == 0:
            return
        if subprocess.run(["pgrep", "-f", "hopper_fa3_setup"], capture_output=True).returncode != 0:
            return  # build is not running: the import failure will be reported by the sweep
        print("waiting for the FA3 build ...", flush=True)
        time.sleep(30)


def collect(dir_: Path):
    ok, bad = set(), {}
    for f in dir_.glob("*/runs.csv"):
        with f.open(newline="") as fh:
            for row in csv.DictReader(fh):
                ok.add((row["method"], row["mask"], row["pass_type"], int(row["N"])))
    for f in dir_.glob("*/failures.csv"):
        with f.open(newline="") as fh:
            for row in csv.DictReader(fh):
                bad[(row["method"], row["mask"], row["pass_type"], int(row["N"]))] = row["error"]
    for f in dir_.glob("*/oom.csv"):
        with f.open(newline="") as fh:
            for row in csv.DictReader(fh):
                bad[(row["method"], row["mask"], row["pass_type"], int(row["N"]))] = "out of memory (unexpected at this size)"
    return ok, bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="preflight")
    p.add_argument("--session", choices=["a100", "hopper"], default="a100")
    p.add_argument("--fa1-python", default=str(Path.home() / "fa1-venv/bin/python"))
    p.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ns = [512] if a.quick else [512, 4096]
    required = set(REQUIRED[a.session])
    methods = EXACT_LIB + APPROX + TRITON + (["flash_attn_v1"] if a.session == "a100" else ["flash_attn_v3"])
    if a.quick:  # a dry run on a consumer GPU: official FA1/FA3 cannot run there, so they are not required
        required -= {"flash_attn_v1", "flash_attn_v3"}
    results: dict[str, list[str]] = {}
    for m in methods:
        py = [a.fa1_python, "-u"] if m == "flash_attn_v1" else [sys.executable, "-u"]
        if m == "flash_attn_v3" and not a.quick:
            wait_for_fa3()
        problems = []
        for tag, (b, h, d) in {"S1": (1, 8, 128), "S3small": (4, 8, 64)}.items():
            if m == "flash_attn_v3" and tag != "S1":
                continue
            rc, tail = run_method(m, out, py, ns, b, h, d, f"{m}_{tag}")
            ok, bad = collect(out / f"{m}_{tag}")
            if rc != 0 and not ok and not bad:
                problems.append(f"{tag}: sweep crashed: {tail.strip().splitlines()[-1][:160] if tail.strip() else rc}")
            for key, err in sorted(bad.items()):
                problems.append(f"{tag} {key[1]} {key[2]} N={key[3]}: {err[:140]}")
            expected = [(m, mask, ps, n) for mask in ("noncausal", "causal") for ps in PASSES for n in ns
                        if not (mask == "causal" and m == "linformer")]
            missing = [e for e in expected if e not in ok and e not in bad]
            if missing and not (rc != 0 and not ok and not bad):
                problems.append(f"{tag}: {len(missing)} configurations produced nothing")
        results[m] = problems
    print("\nPREFLIGHT RESULT")
    failed_required = []
    for m, probs in results.items():
        tag = "REQUIRED" if m in required else "optional"
        print(f"  {'FAIL' if probs else 'ok  '} {m:20s} ({tag})")
        for line in probs[:6]:
            print(f"        {line}")
        if probs and m in required:
            failed_required.append(m)
    if failed_required:
        print(f"\nSTOP: required methods failed: {', '.join(failed_required)}. Fix these before timed runs.")
        return 1
    print("\nAll required methods run. Optional failures are recorded; their rows will be marked as failures in the data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
