"""One-command GPU session: priority-ordered stages, a time budget, fail-fast preflight and a manifest.

# AI-assisted: whole script.

Why it exists: a paid GPU instance should spend its minutes on timed data, not on discovering that a
wrapper crashes at N = 4096 or that an earlier command was resumed over the wrong shape. So:

  1. `preflight` runs every method through every pass type and mask at a tiny size (about 5 minutes)
     and refuses to continue while a REQUIRED method fails. Failures are listed with their errors.
  2. Stages run in priority order (what the paper cannot do without comes first). Each stage has a
     cost estimate; a stage that no longer fits the remaining budget is skipped and reported, never
     half-run. Every stage is resumable (the sweep driver skips finished configurations).
  3. After each sweep stage `verify` checks that every (method, mask, pass, N) was either measured,
     logged as out of memory, or logged as failed. Nothing may be silently missing.
  4. `manifest.json` records commit, environment, per-stage status and time, and SHA-256 of every
     output file, so the data can be downloaded and checked before the instance is stopped.

    python -m scripts.session --session a100 --out session_a100 --budget-min 240
    python -m scripts.session --session a100 --list              # stages, estimates, commands
    python -m scripts.session --session hopper --out session_h100 --budget-min 150
    python -m scripts.session --session a100 --quick --out /tmp/q   # tiny dry run on any GPU

The session never stops or terminates an instance. Stopping it is a separate, human decision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# ---- method groups --------------------------------------------------------------------------------
EXACT_LIB = ["naive", "rabe_staats", "sdpa_math", "sdpa_efficient", "sdpa_flash", "sdpa_cudnn", "flash_attn"]
APPROX = ["performer", "linformer"]
RQ1_METHODS = EXACT_LIB + APPROX
TRITON = ["triton_naive", "triton_rabe_staats", "triton_fa1", "triton_fa2"]
# Methods whose failure in preflight stops the session. cuDNN is optional (hardware/build dependent).
REQUIRED = {"a100": ["naive", "rabe_staats", "sdpa_math", "sdpa_efficient", "sdpa_flash", "flash_attn",
                     "performer", "linformer", "triton_naive", "triton_rabe_staats", "triton_fa1",
                     "triton_fa2", "flash_attn_v1"],
            "hopper": ["naive", "sdpa_flash", "sdpa_efficient", "flash_attn", "flash_attn_v3", "triton_fa1",
                       "triton_fa2"]}

# Shapes (batch, heads, head_dim). S1 is fixed by the proposal; the others vary one thing at a time.
SHAPES = {"S1": (1, 8, 128), "S2": (1, 8, 64), "S3": (8, 32, 128), "S4": (64, 16, 64), "RQ2": (1, 128, 128)}


@dataclass
class Stage:
    name: str
    est_min: float                 # estimate on the target GPU, from measured A100 times (see docs)
    cmds: list[list[str]]          # commands run in order; any failure marks the stage failed, the rest still run
    critical: bool = False         # a failed critical stage aborts the session
    outputs: list[str] = field(default_factory=list)   # result dirs to hash into the manifest
    verify: list[dict] = field(default_factory=list)   # sweep completeness checks
    why: str = ""                  # which RQ / paper element needs it


def py(*a):  # command using the current interpreter
    return [sys.executable, "-u", *a]


def sweep(out, methods, shape, ns, *, mask="both", pas="all", extra=(), python=None, repeats=10):
    b, h, d = SHAPES[shape]
    cmd = (python or [sys.executable, "-u"]) + ["-m", "bench.sweep", "--methods", *methods, "--batch", str(b),
                                                "--heads", str(h), "--head-dim", str(d), "--n", *map(str, ns),
                                                "--mask", mask, "--pass-type", pas, "--repeats", str(repeats),
                                                "--warmup", "3", "--dtype", "bf16", "--out-dir", out, *extra]
    return cmd


def build_stages(session: str, root: Path, quick: bool, fa1_python: str) -> list[Stage]:
    r = lambda s: str(root / s)  # noqa: E731
    big = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    ns_full = [512, 1024] if quick else big
    ns_rq2 = [512, 1024] if quick else [1024, 2048, 4096, 8192, 16384]
    reps = 2 if quick else 10
    fa1 = [fa1_python, "-u"]
    st: list[Stage] = []

    if session == "a100":
        required = REQUIRED["a100"]
        st.append(Stage("preflight", 6, [py("-m", "scripts.preflight", "--out", r("preflight"), "--session", session,
                                         "--fa1-python", fa1_python, *(["--quick"] if quick else []))],
                        critical=True, outputs=["preflight"],
                        why="finds crashing wrappers in minutes instead of mid-sweep"))
        # S1 = proposal shape. Rabe-Staats runs are the cost driver, so S3 and S4 are capped (see docs/session-plan.md).
        st.append(Stage("rq1_S1", 16, [
            sweep(r("rq1_S1"), RQ1_METHODS, "S1", ns_full, extra=["--max-call-s", "600"], repeats=reps),
            sweep(r("rq1_S1"), ["flash_attn_v1"], "S1", ns_full, python=fa1, extra=["--max-call-s", "600"], repeats=reps)],
            outputs=["rq1_S1"], verify=[dict(dir="rq1_S1", methods=RQ1_METHODS + ["flash_attn_v1"], shape="S1",
                                              ns=ns_full, passes=["forward", "backward", "forward_backward"])],
            why="RQ1, RQ4, RQ6: speed, memory and scaling at the proposal shape"))
        st.append(Stage("accuracy", 5, [
            py("-m", "scripts.accuracy_sweep", "--heads", "8", "--n", *(["512"] if quick else ["512", "1024", "2048", "4096"]),
               "--out", r("accuracy")),
            sweep(r("accuracy_large"), ["sdpa_flash", "flash_attn", "naive", "rabe_staats", "performer", "linformer",
                                       "triton_fa2"], "S1", [512] if quick else [8192, 16384, 32768],
                  mask="noncausal", pas="forward", extra=["--check-error", "--error-chunked", "--error-max-n", "32768"],
                  repeats=3)],
            outputs=["accuracy", "accuracy_large"],
            why="RQ3: error under 4 synthetic input types + real GPT-2 activations, and at N where speed crosses over"))
        st.append(Stage("rq3_scale_pareto", 8, [py("-m", "scripts.pareto_approx", "--out", r("rq3_pareto"),
                                                   *(["--quick"] if quick else []))],
                        outputs=["rq3_pareto"], why="RQ3: Performer/Linformer error against time and memory"))
        st.append(Stage("rq2_triton", 55, [
            *([] if quick else [py("-m", "scripts.tune_triton", "--only", "fa1", "fa2", "naive", "rabe_staats")]
              if not _tuned_for_gpu() else []),
            sweep(r("rq2_h128"), TRITON + ["flash_attn", "sdpa_flash", "sdpa_efficient", "sdpa_math", "naive",
                                            "rabe_staats", "sdpa_cudnn"], "RQ2", ns_rq2, extra=["--max-call-s", "300"], repeats=reps),
            sweep(r("rq2_h8"), TRITON, "S1", ns_full, extra=["--max-call-s", "300"], repeats=reps),
            sweep(r("rq2_h128"), ["flash_attn_v1"], "RQ2", ns_rq2, python=fa1, extra=["--max-call-s", "300"], repeats=reps)],
            outputs=["rq2_h128", "rq2_h8", "configs/tuning"],
            verify=[dict(dir="rq2_h128", methods=TRITON + ["flash_attn", "flash_attn_v1", "sdpa_flash",
                                                          "sdpa_efficient", "sdpa_math", "naive", "rabe_staats"],
                         shape="RQ2", ns=ns_rq2, passes=["forward", "backward", "forward_backward"])],
            why="RQ2: I/O awareness against engineering, same-stack (Triton) and official CUDA"))
        shape_methods = [m for m in RQ1_METHODS if m != "sdpa_cudnn"] + ["sdpa_cudnn"]
        st.append(Stage("rq1_S2", 8, [sweep(r("rq1_S2"), shape_methods, "S2", ns_full, extra=["--max-call-s", "300"], repeats=reps),
                                      sweep(r("rq1_S2"), ["flash_attn_v1"], "S2", ns_full, python=fa1, extra=["--max-call-s", "300"], repeats=reps)],
                        outputs=["rq1_S2"], why="RQ1/RQ4: head-dimension sensitivity (d = 64, the FA papers' setting)"))
        # Per-method N caps for S3/S4 (docs/session-plan.md): Rabe-Staats at S3 to 64K alone is ~270 min.
        cap_s3 = [n for n in ns_full if n <= 16384]
        st.append(Stage("rq1_S3", 30, [
            sweep(r("rq1_S3"), ["flash_attn", "sdpa_flash", "sdpa_efficient", "linformer", "performer"], "S3",
                  ns_full, extra=["--max-call-s", "240"], repeats=reps),
            # cuDNN SDPA hit "illegal memory access" in the S3 backward at N=32768 on the A100 (2026-11-29), which
            # poisons the CUDA context and kills the rest of the process. It runs alone and is capped at N <= 16384.
            sweep(r("rq1_S3"), ["sdpa_cudnn"], "S3", [n for n in ns_full if n <= 16384], extra=["--max-call-s", "240"], repeats=reps),
            sweep(r("rq1_S3"), ["naive", "sdpa_math", "rabe_staats"], "S3", cap_s3, extra=["--max-call-s", "240"], repeats=reps),
            sweep(r("rq1_S3"), ["flash_attn_v1"], "S3", ns_full, python=fa1, extra=["--max-call-s", "240"], repeats=reps)],
            outputs=["rq1_S3"], why="RQ1/RQ4: occupancy (256 head-batches fill the GPU even at small N)"))
        st.append(Stage("rq1_S4", 22, [
            sweep(r("rq1_S4"), ["flash_attn", "sdpa_flash", "sdpa_efficient", "linformer", "performer",
                                "naive", "sdpa_math", "rabe_staats"], "S4", ns_full, extra=["--max-call-s", "240"], repeats=reps),
            sweep(r("rq1_S4"), ["sdpa_cudnn"], "S4", [n for n in ns_full if n <= 16384], extra=["--max-call-s", "240"], repeats=reps),
            sweep(r("rq1_S4"), ["flash_attn_v1"], "S4", ns_full, python=fa1, extra=["--max-call-s", "240"], repeats=reps)],
            outputs=["rq1_S4"], why="RQ1: the FA1 paper's own setting (B=64, H=16, d=64)"))
        st.append(Stage("sparsity", 10, [py("-m", "study.sparsity", "--out", r("sparsity"), *(["--quick"] if quick else []))],
                        outputs=["sparsity"], why="own version of the sparsity pilot, on GPU (compare with the CPU pilot)"))
        st.append(Stage("nsight", 35, [["bash", "scripts/ncu_rq2.sh"]] if not quick else [],
                        outputs=["results_ncu"], why="RQ2: measured HBM traffic (A100 metric names)"))
        st.append(Stage("repro_check", 4, [sweep(r("repro_check"), ["flash_attn", "sdpa_flash"], "S1", [1024, 4096, 16384],
                                                  extra=[], repeats=reps)],
                        outputs=["repro_check"], why="RQ6: does a late rerun match the early run (drift within the session)"))
    elif session == "a100x":  # follow-up stages on the same instance after the main session (gaps found in the audit)
        S1m = ["flash_attn", "sdpa_flash", "naive"]
        st.append(Stage("gradient_check", 4, [py("-m", "scripts.gradient_check", "--out", r("gradcheck")),
                                               [fa1_python, "-u", "-m", "scripts.gradient_check", "--methods", "flash_attn_v1", "--out", r("gradcheck_fa1")]],
                        outputs=["gradcheck", "gradcheck_fa1"], why="closed-form FP64 gradient check of every method (study.validation)"))
        st.append(Stage("s4_cudnn_fix", 3, [sweep(r("rq1_S4_cudnn_fix"), ["sdpa_cudnn"], "S4", [n for n in ns_full if n <= 8192],
                                                  extra=["--max-call-s", "240"], repeats=reps)],
                        outputs=["rq1_S4_cudnn_fix"], why="S4 cuDNN forward+backward and causal backward were lost to the 2^30-element crash"))
        st.append(Stage("sparsity_seeded", 4, [py("-m", "study.sparsity", "--out", r("sparsity_seeded"))],
                        outputs=["sparsity_seeded"], why="seeded GPU arms, window-arm accuracy against FP64"))
        st.append(Stage("linformer_variants", 3, [py("-m", "scripts.accuracy_sweep", "--heads", "8", "--n", "512", "1024", "2048", "4096", "--out", r("accuracy_v2"))],
                        outputs=["accuracy_v2"], why="adds the Linformer pooling projection (smooth-input case) to the accuracy study"))
        st.append(Stage("fp16_vs_bf16", 8, [sweep(r("fp16_vs_bf16"), S1m + ["triton_fa2"], "S1", [1024, 4096, 16384], pas="both", repeats=reps,
                                                  extra=["--dtype", "bf16", "--check-error", "--error-chunked", "--error-max-n", "16384"]),
                                            sweep(r("fp16_vs_bf16"), S1m + ["triton_fa2"], "S1", [1024, 4096, 16384], pas="both", repeats=reps,
                                                  extra=["--dtype", "fp16", "--check-error", "--error-chunked", "--error-max-n", "16384"])],
                        outputs=["fp16_vs_bf16"], why="RQ6: same-session fp16 against bf16, speed and error"))
        st.append(Stage("call_overhead", 3, [py("-m", "scripts.call_overhead", "--out", r("overhead"))],
                        outputs=["overhead"], why="RQ6: eager launch overhead against CUDA-graph replay at small N"))
        st.append(Stage("kernel_trace", 3, [py("-m", "scripts.kernel_trace", "--method", "naive", "--out", r("trace")),
                                            py("-m", "scripts.kernel_trace", "--method", "naive", "--causal", "--out", r("trace"))],
                        outputs=["trace"], why="RQ4: kernel-level view of the dip in naive's speedup near N=16K"))
        st.append(Stage("drift_repeat", 9, [sweep(r(f"drift_{i}"), ["flash_attn", "sdpa_flash"], "S1", [1024, 4096, 16384], mask="noncausal",
                                                  pas="forward", repeats=reps) for i in (1, 2, 3)],
                        outputs=["drift_1", "drift_2", "drift_3"], why="three fresh-process repeats with per-row clock, temperature and throttle state"))
        st.append(Stage("tile_ablation", 45, [py("-m", "scripts.tile_ablation", "--out", r("tiles"), *(["--quick"] if quick else []))],
                        outputs=["tiles"], why="RQ2: does runtime follow bytes when only the tile changes (timing pass)"))
        st.append(Stage("tile_ablation_ncu", 25, [py("-m", "scripts.tile_ablation", "--out", r("tiles"), "--ncu", *(["--quick"] if quick else []))],
                        outputs=["tiles"], why="RQ2: Nsight DRAM bytes for each tile setting"))
    elif session == "hopperx":  # clock-locked rerun and the missing H100 checks
        lock = int(os.environ.get("H100_LOCK_MHZ", "1050"))
        hm = ["naive", "rabe_staats", "sdpa_math", "sdpa_efficient", "sdpa_flash", "sdpa_cudnn", "flash_attn", "flash_attn_v3", "performer", "linformer"]
        st.append(Stage("lock_clock", 1, [["bash", "-c", f"sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc {lock},{lock} && nvidia-smi --query-gpu=clocks.sm,clocks.max.sm --format=csv"]],
                        critical=True, why=f"fix the SM clock at {lock} MHz so every row runs at the same speed (reversed by unlock_clock)"))
        st.append(Stage("gradient_check", 3, [py("-m", "scripts.gradient_check", "--out", r("gradcheck"))], outputs=["gradcheck"],
                        why="FA3 and the other methods against closed-form FP64 gradients"))
        st.append(Stage("lineage_S1_locked", 14, [sweep(r("lineage_S1_locked"), hm, "S1", ns_full, extra=["--max-call-s", "600"], repeats=reps)],
                        outputs=["lineage_S1_locked"], verify=[dict(dir="lineage_S1_locked", methods=hm, shape="S1", ns=ns_full, passes=["forward", "backward", "forward_backward"])],
                        why="RQ5: FA2 against FA3, same shape as before, clock locked, clock state in every row"))
        st.append(Stage("lineage_S2_locked", 3, [sweep(r("lineage_S2_locked"), ["flash_attn", "flash_attn_v3", "sdpa_flash", "sdpa_cudnn"], "S2", ns_full,
                                                       extra=["--max-call-s", "300"], repeats=reps)], outputs=["lineage_S2_locked"], why="RQ5: d = 64, clock locked"))
        st.append(Stage("lineage_triton_locked", 9, [sweep(r("lineage_triton_locked"), TRITON + ["flash_attn", "flash_attn_v3", "sdpa_flash"], "RQ2", ns_rq2,
                                                          extra=["--max-call-s", "300"], repeats=reps)], outputs=["lineage_triton_locked"],
                        why="RQ5: Triton FA1/FA2 against official FA2/FA3 on the same Hopper GPU, clock locked (tuned tiles from the first run)"))
        st.append(Stage("nsight_h100", 30, [["bash", "scripts/ncu_install.sh"], ["env", "SKIP_FA1=1", "HOPPER=1", "bash", "scripts/ncu_rq2.sh"]] if not quick else [],
                        outputs=["results_ncu"], why="RQ2/RQ5: measured DRAM bytes on Hopper (no official FA1 here)"))
        st.append(Stage("unlock_clock", 1, [["bash", "-c", "sudo nvidia-smi -rgc && nvidia-smi --query-gpu=clocks.sm,clocks.max.sm --format=csv"]],
                        why="restore the default clock behaviour"))
    else:  # hopper
        required = REQUIRED["hopper"]
        st.append(Stage("preflight", 6, [py("-m", "scripts.preflight", "--out", r("preflight"), "--session", session,
                                         *(["--quick"] if quick else []))], critical=True, outputs=["preflight"],
                        why="FA3 and every comparison arm must run before timing"))
        hm = ["naive", "rabe_staats", "sdpa_math", "sdpa_efficient", "sdpa_flash", "sdpa_cudnn", "flash_attn",
              "flash_attn_v3", "performer", "linformer"]
        st.append(Stage("lineage_S1", 14, [sweep(r("lineage_S1"), hm, "S1", ns_full, extra=["--max-call-s", "600"], repeats=reps)],
                        outputs=["lineage_S1"], verify=[dict(dir="lineage_S1", methods=hm, shape="S1", ns=ns_full,
                                                             passes=["forward", "backward", "forward_backward"])],
                        why="RQ5: FA2 against FA3 on the same Hopper GPU, same shape and harness as the A100 study"))
        st.append(Stage("lineage_S2", 5, [sweep(r("lineage_S2"), ["flash_attn", "flash_attn_v3", "sdpa_flash", "sdpa_cudnn"], "S2", ns_full,
                                                extra=["--max-call-s", "300"], repeats=reps)],
                        outputs=["lineage_S2"], why="RQ5: d = 64, the shape used in the FA3 paper"))
        st.append(Stage("lineage_triton", 30, [
            *([] if quick else [py("-m", "scripts.tune_triton", "--only", "fa1", "fa2")] if not _tuned_for_gpu() else []),
            sweep(r("lineage_triton"), TRITON + ["flash_attn", "flash_attn_v3", "sdpa_flash"], "RQ2", ns_rq2,
                  extra=["--max-call-s", "300"], repeats=reps)],
            outputs=["lineage_triton", "configs/tuning"],
            why="RQ5: separates hardware from algorithm (Triton FA1/FA2 on the same Hopper GPU)"))
        st.append(Stage("accuracy", 3, [sweep(r("accuracy_large"), ["sdpa_flash", "flash_attn", "flash_attn_v3"], "S1",
                                              [512] if quick else [4096, 16384, 32768], mask="noncausal", pas="forward",
                                              extra=["--check-error", "--error-chunked", "--error-max-n", "32768"], repeats=3)],
                        outputs=["accuracy_large"], why="FA3 numerical error against FP64"))
    for s in st:
        if s.name != "preflight" and not quick:
            s.est_min = round(s.est_min * 1.15, 1)  # allocation, warm-up and import overhead
    return st


def _tuned_for_gpu() -> bool:
    """True when configs/tuning/<this GPU>.json already exists (reuse it; do not spend minutes re-tuning)."""
    try:
        from bench import metadata

        meta = metadata.collect(0)
        return (Path("configs/tuning") / f"{metadata.gpu_slug(meta['gpu'])}.json").exists()
    except Exception:  # noqa: BLE001 - no GPU on the planning machine
        return False


# ---- verification ---------------------------------------------------------------------------------
def verify_sweep(root: Path, check: dict) -> list[str]:
    """Every (method, mask, pass, N) must appear in runs.csv, oom.csv or failures.csv. Returns problems."""
    problems = []
    seen, ok_rows = set(), 0
    for f in (root / check["dir"]).glob("*/*.csv"):
        if f.name not in ("runs.csv", "oom.csv", "failures.csv"):
            continue
        with f.open(newline="") as fh:
            for row in csv.DictReader(fh):
                seen.add((row["method"], row["mask"], row["pass_type"], int(row["N"]), f.name))
                ok_rows += f.name == "runs.csv"
    b, h, d = SHAPES[check["shape"]]
    for m in check["methods"]:
        for mask in ("noncausal", "causal"):
            if mask == "causal" and m == "linformer":
                continue
            for p in check["passes"]:
                for n in check["ns"]:
                    hit = [x for x in seen if x[:4] == (m, mask, p, n)]
                    if hit:
                        continue
                    # a smaller N that hit out-of-memory or the time budget legitimately ends the series
                    stopped = any(x[0] == m and x[1] == mask and x[2] == p and x[3] < n and x[4] != "runs.csv" for x in seen)
                    if not stopped:
                        problems.append(f"MISSING {check['dir']}: {m} {mask} {p} N={n}")
    return problems


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", choices=["a100", "hopper", "a100x", "hopperx"], required=True)
    p.add_argument("--out", default="session_out")
    p.add_argument("--budget-min", type=float, default=240)
    p.add_argument("--only", nargs="+", help="run just these stages (preflight still runs first unless --skip-preflight)")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--list", action="store_true", help="print stages, estimates and commands, run nothing")
    p.add_argument("--quick", action="store_true", help="tiny sizes and 2 repeats, for a dry run on any GPU")
    p.add_argument("--fa1-python", default=str(Path.home() / "fa1-venv/bin/python"))
    a = p.parse_args(argv)

    root = Path(a.out).resolve()
    stages = build_stages(a.session, root, a.quick, a.fa1_python)
    if a.only:
        stages = [s for s in stages if s.name in a.only or (s.name == "preflight" and not a.skip_preflight)]
    if a.list:
        print(f"session {a.session}: budget {a.budget_min} min; total estimate {sum(s.est_min for s in stages):.0f} min")
        for s in stages:
            print(f"\n[{s.name}] ~{s.est_min} min{' (critical)' if s.critical else ''}: {s.why}")
            for c in s.cmds:
                print("   " + " ".join(shlex.quote(x) for x in c))
        return 0

    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    t0 = time.time()
    manifest = {"session": a.session, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "quick": a.quick, "budget_min": a.budget_min, "stages": {}}
    try:
        manifest["git_commit"] = (Path("COMMIT").read_text().strip() if Path("COMMIT").exists() else
                                  subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip())
    except Exception:  # noqa: BLE001
        manifest["git_commit"] = "unknown"
    aborted = False
    for s in stages:
        elapsed = (time.time() - t0) / 60
        remaining = a.budget_min - elapsed
        done_marker = root / "done" / s.name
        if done_marker.exists():
            print(f"[{s.name}] already done, skipping", flush=True)
            manifest["stages"][s.name] = {"status": "done-earlier"}
            continue
        if aborted:
            manifest["stages"][s.name] = {"status": "not-run (preflight failed)"}
            continue
        if s.est_min > remaining and not s.critical:
            print(f"[{s.name}] SKIPPED: needs ~{s.est_min} min, {remaining:.0f} min of budget left", flush=True)
            manifest["stages"][s.name] = {"status": "skipped-budget", "est_min": s.est_min}
            continue
        print(f"\n=== [{s.name}] start, elapsed {elapsed:.0f} min, ~{s.est_min} min est: {s.why}", flush=True)
        ts, status = time.time(), "ok"
        log = root / "logs" / f"{s.name}.log"
        with log.open("a") as lf:
            for c in s.cmds:
                lf.write("$ " + " ".join(shlex.quote(x) for x in c) + "\n")
                lf.flush()
                try:
                    rc = subprocess.run(c, stdout=lf, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
                except FileNotFoundError as e:  # e.g. the FA1 venv does not exist on this machine
                    lf.write(f"cannot start: {e}\n")
                    rc = 127
                if rc != 0 and status == "ok":  # keep going: later commands (e.g. other shapes) are independent
                    status = f"failed (exit {rc}); see {log}"
        problems: list[str] = []
        for chk in s.verify:
            problems += verify_sweep(root, chk)
        if problems:
            (root / "logs" / f"{s.name}.missing.txt").write_text("\n".join(problems))
            if status == "ok":
                status = f"incomplete ({len(problems)} missing configs)"
        dur = (time.time() - ts) / 60
        manifest["stages"][s.name] = {"status": status, "minutes": round(dur, 1), "est_min": s.est_min}
        print(f"=== [{s.name}] {status} in {dur:.1f} min (estimate {s.est_min})", flush=True)
        if status == "ok":
            (root / "done").mkdir(exist_ok=True)
            done_marker.write_text(time.strftime("%FT%T"))
        if s.critical and status != "ok":
            print("Critical stage did not pass. Fix it before spending more GPU time.", flush=True)
            aborted = True
    manifest["total_minutes"] = round((time.time() - t0) / 60, 1)
    hashes = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and "logs" not in f.parts[len(root.parts):][:1]:
            hashes[str(f.relative_to(root))] = sha256(f)
    manifest["sha256"] = hashes
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nmanifest: {root / 'manifest.json'} ({len(hashes)} files hashed). Download the session folder, "
          "verify the hashes, and only then decide about the instance.", flush=True)
    return 1 if aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
