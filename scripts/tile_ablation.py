"""RQ2 tile-size ablation: does runtime follow HBM bytes when only the tile shape changes?

# AI-assisted: whole script. Implements "RQ2 tile-size ablation specification" in docs/rq-change-document.md.

Same algorithm, same kernel code, only (BLOCK_M, BLOCK_N, stages) varied; num_warps = 4. Triton FA1 and FA2, forward and backward.
bf16, d = 128, batch 1, 128 heads, seed 0. One fresh process per tile setting, randomized run order.
Timing: N in {4096, 8192}, non-causal and causal, 10 warm-up and 10 timed repeats (median and IQR).
Nsight Compute: N = 4096 non-causal, one profiled call per setting. For the backward ablation only `out.backward()` is profiled
(the forward runs before the profiler starts, at its tuned tile).

Facts established from the code (open check 2): the FA2 backward launches TWO kernels. dK/dV takes its tile from
`flash_config(bwd=True)` (TUNED key "bwd"); dQ takes its own from `dq_config` (TUNED key "bwd_dq"). The FA2 backward ablation sets BOTH
to the same (BM, BN, stages) and says so; per-kernel bytes are kept in ncu_kernels.csv so the two can be separated.

    python -m scripts.tile_ablation --out results_tiles                    # timing, all settings (about 40 min on an A100)
    python -m scripts.tile_ablation --out results_tiles --ncu              # then Nsight bytes (about 20 min, needs sudo -E)
    python -m scripts.tile_ablation --out /tmp/t --quick                   # tiny dry run
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

WARPS = 4
D, HEADS = 128, 128
NS = (4096, 8192)
GRIDS = {  # (version, kind): (BMs, BNs, stages)
    (1, "fwd"): ((32, 64, 128), (32, 64, 128), (1, 2)),
    (2, "fwd"): ((32, 64, 128), (32, 64, 128), (1, 2)),
    (1, "bwd"): ((16, 32, 64, 128), (32, 64, 128), (1, 2)),
    (2, "bwd"): ((16, 32, 64, 128), (32, 64, 128), (1, 2)),
}
PROBES = [(1, "fwd", bm, 256, WARPS, 1) for bm in (32, 64)]  # open check 1: does BN = 256 fit in shared memory?
METRICS = ["dram__bytes_read.sum", "dram__bytes_write.sum", "gpu__time_duration.sum",
           "dram__throughput.avg.pct_of_peak_sustained_elapsed", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
           "launch__registers_per_thread", "launch__shared_mem_per_block_static", "launch__shared_mem_per_block_dynamic",
           "sm__warps_active.avg.pct_of_peak_sustained_active"]


def all_settings(quick=False):
    s = []
    for (v, kind), (bms, bns, sts) in GRIDS.items():
        for bm, bn, st in itertools.product(bms, bns, sts):
            s.append((v, kind, bm, bn, WARPS, st))
    s += PROBES
    if quick:
        s = [x for x in s if x[2:] in ((64, 64, 4, 1), (64, 256, 4, 1))][:6]
    return s


def apply_tile(version, kind, bm, bn, warps, stages):
    import torch

    from bench.triton_attn import _util

    dn = _util.dtype_name(torch.bfloat16)
    tile = (bm, bn, warps, stages)
    _util.TUNED["flash"][(version, kind, D, dn)] = tile
    if kind == "bwd" and version == 2:
        _util.TUNED["flash"][(version, "bwd_dq", D, dn)] = tile  # the dQ kernel reads its own table entry


def child_time(a):
    import torch

    from bench import clocks, methods, metadata
    from bench.timing import measure

    apply_tile(a.version, a.kind, a.bm, a.bn, a.warps, a.stages)
    meta = metadata.collect(0)
    name = f"triton_fa{a.version}"
    rows = []
    for n in NS:
        for mask in ("noncausal", "causal"):
            causal = mask == "causal"
            mode = "forward" if a.kind == "fwd" else "backward"
            gen = torch.Generator(device="cuda").manual_seed(0)
            q, k, v, leaves = methods.make_qkv(name, (1, HEADS, n, D), torch.bfloat16, "cuda", gen, requires_grad=mode != "forward")
            fn = methods.build(name, n, D, "cuda", 0)
            res = measure(fn, q, k, v, causal=causal, backward=mode != "forward", warmup=a.warmup, repeats=a.repeats,
                          leaves=leaves, mode=mode)
            st = clocks.gpu_state(0)
            for i, m in enumerate(res):
                rows.append({"version": a.version, "kind": a.kind, "BM": a.bm, "BN": a.bn, "warps": a.warps, "stages": a.stages,
                             "N": n, "mask": mask, "repeat": i, "runtime_ms": round(m.runtime_ms, 6),
                             "peak_memory_mb": round(m.peak_memory_mb, 3), "gpu": meta["gpu"], "git_commit": meta["git_commit"], **st})
            del q, k, v, leaves
            torch.cuda.empty_cache()
    print(json.dumps(rows))


def child_profile(a):
    import torch

    from bench import methods

    apply_tile(a.version, a.kind, a.bm, a.bn, a.warps, a.stages)
    name, n = f"triton_fa{a.version}", 4096
    gen = torch.Generator(device="cuda").manual_seed(0)
    bwd = a.kind == "bwd"
    q, k, v, leaves = methods.make_qkv(name, (1, HEADS, n, D), torch.bfloat16, "cuda", gen, requires_grad=bwd)
    fn = methods.build(name, n, D, "cuda", 0)
    go = torch.randn_like(q)

    def prep():
        return fn(q, k, v, causal=False)

    for _ in range(3):  # warm-up, includes compilation
        o = prep()
        if bwd:
            o.backward(go)
            for t in leaves:
                t.grad = None
    torch.cuda.synchronize()
    o = prep()  # forward (graph kept for the backward ablation) runs OUTSIDE the profiled region
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    if bwd:
        o.backward(go)
    else:
        with torch.no_grad():
            o = fn(q, k, v, causal=False)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


def parse_ncu(csv_text):
    """Per-kernel rows from `ncu --csv --page raw --print-units base` output."""
    lines = [ln for ln in csv_text.splitlines() if ln.startswith('"')]
    if not lines:
        return []
    rd = csv.DictReader(lines)
    rows = []
    for r in rd:
        if r.get("Kernel Name") in (None, "", "Kernel Name"):
            continue
        rows.append(r)
    return rows


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def run_ncu(setting, out_dir, ncu):
    v, kind, bm, bn, w, st = setting
    cmd = ["sudo", "-E", "env", f"HOME={os.environ['HOME']}", f"PATH={os.environ['PATH']}", ncu, "--profile-from-start", "off",
           "--metrics", ",".join(METRICS), "--csv", "--page", "raw", "--print-units", "base", sys.executable, "-m", "scripts.tile_ablation",
           "--child-profile", "--version", str(v), "--kind", kind, "--bm", str(bm), "--bn", str(bn), "--warps", str(w), "--stages", str(st)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    rows = parse_ncu(r.stdout)
    return rows, (r.stderr[-300:] if not rows else "")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results_tiles")
    p.add_argument("--ncu", action="store_true", help="run the Nsight Compute pass instead of the timing pass")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=10)
    for opt, typ in (("--version", int), ("--bm", int), ("--bn", int), ("--warps", int), ("--stages", int)):
        p.add_argument(opt, type=typ)
    p.add_argument("--kind")
    p.add_argument("--child-time", action="store_true")
    p.add_argument("--child-profile", action="store_true")
    a = p.parse_args(argv)
    if a.child_time:
        return child_time(a)
    if a.child_profile:
        return child_profile(a)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = all_settings(a.quick)
    random.Random(a.seed).shuffle(settings)
    if a.quick:
        a.warmup, a.repeats = 2, 3
    if not a.ncu:
        runs, fails = out / "runs.csv", out / "failures.csv"
        done = set()
        if runs.exists():
            with runs.open() as f:
                done = {(int(r["version"]), r["kind"], int(r["BM"]), int(r["BN"]), int(r["warps"]), int(r["stages"])) for r in csv.DictReader(f)}
        for i, s in enumerate(settings):
            if s in done:
                continue
            v, kind, bm, bn, w, st = s
            cmd = [sys.executable, "-m", "scripts.tile_ablation", "--child-time", "--version", str(v), "--kind", kind, "--bm", str(bm),
                   "--bn", str(bn), "--warps", str(w), "--stages", str(st), "--warmup", str(a.warmup), "--repeats", str(a.repeats)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            try:
                rows = json.loads(r.stdout.strip().splitlines()[-1])
                new = not runs.exists()
                with runs.open("a", newline="") as f:
                    w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
                    if new:
                        w_.writeheader()
                    w_.writerows(rows)
                med = sorted(x["runtime_ms"] for x in rows if x["N"] == 4096 and x["mask"] == "noncausal")[len(rows) // 8]
                print(f"[{i + 1}/{len(settings)}] ok   FA{v} {kind} BM={bm} BN={bn} st={st}  N=4096 median {med:.3f} ms", flush=True)
            except Exception:  # noqa: BLE001 - shared-memory OutOfResources etc. is data, not an error to hide
                err = (r.stderr.strip().splitlines() or ["no output"])[-1][:200]
                new = not fails.exists()
                with fails.open("a", newline="") as f:
                    w_ = csv.writer(f)
                    if new:
                        w_.writerow(["version", "kind", "BM", "BN", "warps", "stages", "error"])
                    w_.writerow([v, kind, bm, bn, w, st, err])
                print(f"[{i + 1}/{len(settings)}] FAIL FA{v} {kind} BM={bm} BN={bn} st={st}: {err}", flush=True)
        return 0

    ncu = subprocess.run(["bash", "-c", "command -v ncu || ls /opt/nvidia/nsight-compute/*/ncu | tail -1"], capture_output=True, text=True).stdout.strip()
    kern, summ = out / "ncu_kernels.csv", out / "ncu_summary.csv"
    krows, srows = [], []
    for i, s in enumerate(settings):
        rows, err = run_ncu(s, out, ncu)
        v, kind, bm, bn, w, st = s
        if not rows:
            print(f"[{i + 1}/{len(settings)}] NCU FAIL FA{v} {kind} BM={bm} BN={bn} st={st}: {err}", flush=True)
            srows.append({"version": v, "kind": kind, "BM": bm, "BN": bn, "warps": w, "stages": st, "error": err[:150]})
            continue
        rd = wr = tm = 0.0
        regs = smem = occ = None
        for r in rows:
            name = r["Kernel Name"]
            krows.append({"version": v, "kind": kind, "BM": bm, "BN": bn, "stages": st, "kernel": name[:90],
                          **{m: r.get(m, "") for m in METRICS}})
            if "preprocess" in name or "delta" in name:  # the dO.O row-sum kernel is not part of the ablated tile
                continue
            rd += num(r.get("dram__bytes_read.sum")) or 0.0
            wr += num(r.get("dram__bytes_write.sum")) or 0.0
            tm += num(r.get("gpu__time_duration.sum")) or 0.0
            regs = max(filter(None, [regs, num(r.get("launch__registers_per_thread"))]), default=regs)
            smem = max(filter(None, [smem, (num(r.get("launch__shared_mem_per_block_static")) or 0) + (num(r.get("launch__shared_mem_per_block_dynamic")) or 0)]), default=smem)
            occ = max(filter(None, [occ, num(r.get("sm__warps_active.avg.pct_of_peak_sustained_active"))]), default=occ)
        srows.append({"version": v, "kind": kind, "BM": bm, "BN": bn, "warps": w, "stages": st, "N": 4096, "dram_read_bytes": rd,
                      "dram_write_bytes": wr, "dram_bytes": rd + wr, "gpu_time_ns": tm, "registers_per_thread": regs,
                      "smem_bytes_per_block": smem, "warps_active_pct": occ, "kernels": len(rows)})
        print(f"[{i + 1}/{len(settings)}] ok FA{v} {kind} BM={bm} BN={bn} st={st}: {(rd + wr) / 1e9:.3f} GB, {tm / 1e6:.3f} ms", flush=True)
    for path, rows in ((kern, krows), (summ, srows)):
        if rows:
            cols = sorted({k for r in rows for k in r})
            with path.open("w", newline="") as f:
                w_ = csv.DictWriter(f, fieldnames=cols)
                w_.writeheader()
                w_.writerows(rows)
    print(f"wrote {kern} and {summ}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
