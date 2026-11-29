"""Our version of the attention-sparsity pilot: dropout on dense attention, and real (window) sparsity.

# AI-assisted: whole module. Written from the pilot's published protocol (README of the teammate's
# sparsity_research folder), not from its code, so that the two implementations can be compared.

Arm 1, "dropout" (replicates the pilot): dense scaled dot-product attention, batch 1, one head, d = 64,
non-causal, FP32; inverted dropout applied to the softmax weights with a fixed Bernoulli mask per
(seed, probability); retained weights divided by (1 - p). Masks and inputs are built outside the timed region.
N in 128, 256, 512, 1024; p in 0, .1, .25, .5, .75, .9; seeds 42 to 46; 3 warm-ups, 10 timed repeats; the order
of probabilities is shuffled within each seed. Latency: median of the per-seed medians. Speedup: median over
seeds of (latency at p = 0) / (latency at p), paired by seed. Error: mean absolute error against FP64 attention
using the same mask ("matched"), and against FP64 attention without dropout ("dense deviation").

Arm 2, "window" (GPU only): FlashAttention-2 with a sliding window of w tokens either side (window_size) against
the same kernel without a window, N = 1K to 64K, 8 heads, d = 128, BF16. Skipped blocks are not computed, so this
tests the claim the dropout arm cannot: that real sparsity, unlike zeroed weights, can make attention faster.

Arm 3, "fused dropout" (GPU only): FA2 with dropout_p. Dropout inside the fused kernel still computes every block.

    python -m study.sparsity --device cpu  --out sparsity_cpu
    python -m study.sparsity --device cuda --out sparsity_gpu
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

LENGTHS = (128, 256, 512, 1024)
PROBS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9)
SEEDS = (42, 43, 44, 45, 46)


def dropout_attention(q, k, v, keep_mask, p):
    """softmax(q k^T / sqrt(d)), then weights * mask / (1 - p), then @ v. All in the dtype of q."""
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    w = torch.softmax(s, dim=-1)
    if p > 0:
        w = w * keep_mask / (1.0 - p)
    return w @ v


def _time_ms(fn, device, warmup, repeats):
    out = []
    for i in range(warmup + repeats):
        if device == "cuda":
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            t = a.elapsed_time(b)
        else:
            t0 = time.perf_counter()
            fn()
            t = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            out.append(t)
    return out


def run_dropout_arm(device, lengths, probs, seeds, warmup, repeats, out):
    raw, per_seed = [], []
    for n in lengths:
        for seed in seeds:
            g = torch.Generator(device="cpu").manual_seed(seed)
            q, k, v = (torch.randn(1, 1, n, 64, generator=g).to(device) for _ in range(3))
            order = list(probs)
            random.Random(seed).shuffle(order)
            medians = {}
            masks = {p: (torch.rand(1, 1, n, n, generator=torch.Generator().manual_seed(seed * 1000 + int(p * 100))) >= p)
                     .to(device, torch.float32) for p in order}
            ref_dense = dropout_attention(q.double(), k.double(), v.double(), None, 0.0)
            errs = {}
            for p in order:
                t = _time_ms(lambda p=p: dropout_attention(q, k, v, masks[p], p), device, warmup, repeats)
                medians[p] = float(np.median(t))
                for r, x in enumerate(t, 1):
                    raw.append({"length": n, "seed": seed, "dropout": p, "repeat": r, "runtime_ms": x, "device": device})
                ref_m = dropout_attention(q.double(), k.double(), v.double(), masks[p].double(), p)
                got = dropout_attention(q, k, v, masks[p], p).double()
                errs[p] = ((got - ref_m).abs().mean().item(), (got - ref_dense).abs().mean().item(),
                           1.0 - masks[p].mean().item() if p > 0 else 0.0)
            for p in probs:
                per_seed.append({"length": n, "seed": seed, "dropout": p, "median_ms": medians[p],
                                 "baseline_ms": medians[0.0], "speedup": medians[0.0] / medians[p],
                                 "tokens_per_second": n / (medians[p] / 1e3), "matched_mae": errs[p][0],
                                 "dense_deviation_mae": errs[p][1], "actual_sparsity": errs[p][2], "device": device})
    summary = []
    for n in lengths:
        for p in probs:
            rows = [r for r in per_seed if r["length"] == n and r["dropout"] == p]
            m = np.array([r["median_ms"] for r in rows])
            summary.append({"length": n, "dropout": p, "median_ms": float(np.median(m)),
                            "q1_ms": float(np.percentile(m, 25)), "q3_ms": float(np.percentile(m, 75)),
                            "speedup": float(np.median([r["speedup"] for r in rows])),
                            "tokens_per_second": float(np.median([r["tokens_per_second"] for r in rows])),
                            "actual_sparsity": float(np.mean([r["actual_sparsity"] for r in rows])),
                            "matched_mae": float(np.median([r["matched_mae"] for r in rows])),
                            "dense_deviation_mae": float(np.median([r["dense_deviation_mae"] for r in rows])),
                            "n_seeds": len(rows)})
    _write(out / "dropout_raw_timings.csv", raw)
    _write(out / "dropout_seed_results.csv", per_seed)
    _write(out / "dropout_summary.csv", summary)
    return summary


def run_gpu_arms(lengths, windows, repeats, out):
    """Window and fused-dropout arms. Inputs are seeded (torch.Generator, seed 0) so the run is reproducible.
    The window arm also records accuracy: error against FP64 windowed attention ("matched": the kernel computes what it
    claims) and against FP64 FULL attention ("dense deviation": what skipping blocks changes), for N <= 16384."""
    from flash_attn import flash_attn_func

    from bench.accuracy import chunked_reference_error

    rows, acc = [], []
    for n in lengths:
        gen = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = (torch.randn(1, n, 8, 128, device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(3))
        base = _time_ms(lambda: flash_attn_func(q, k, v), "cuda", 3, repeats)
        rows += [{"arm": "full", "N": n, "window": "", "dropout_p": 0.0, "repeat": i, "runtime_ms": t, "fraction_computed": 1.0}
                 for i, t in enumerate(base)]
        qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))  # [B, H, N, d] views for the FP64 reference
        for w in windows:
            if w >= n:
                continue
            t = _time_ms(lambda w=w: flash_attn_func(q, k, v, window_size=(w, w)), "cuda", 3, repeats)
            frac = min(1.0, (2 * w + 1) / n)
            rows += [{"arm": "window", "N": n, "window": w, "dropout_p": 0.0, "repeat": i, "runtime_ms": x,
                      "fraction_computed": frac} for i, x in enumerate(t)]
            if n <= 16384:
                o = flash_attn_func(q, k, v, window_size=(w, w)).transpose(1, 2)
                m = chunked_reference_error(o, qh, kh, vh, False, window=(w, w))
                d = chunked_reference_error(o, qh, kh, vh, False)
                acc.append({"N": n, "window": w, "fraction_computed": frac, "matched_rel_fro": m["rel_fro"], "matched_max_abs": m["max_abs"],
                            "dense_deviation_rel_fro": d["rel_fro"], "dense_deviation_max_abs": d["max_abs"]})
        for p in (0.1, 0.5, 0.9):
            t = _time_ms(lambda p=p: flash_attn_func(q, k, v, dropout_p=p), "cuda", 3, repeats)
            rows += [{"arm": "fused_dropout", "N": n, "window": "", "dropout_p": p, "repeat": i, "runtime_ms": x,
                      "fraction_computed": 1.0} for i, x in enumerate(t)]
        torch.cuda.empty_cache()
    _write(out / "gpu_arms_raw.csv", rows)
    if acc:
        _write(out / "window_accuracy.csv", acc)
    return rows


def _write(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="sparsity_out")
    p.add_argument("--threads", type=int, default=None, help="CPU threads (the pilot used 2)")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    lengths, seeds, reps = (LENGTHS[:2], SEEDS[:2], 3) if a.quick else (LENGTHS, SEEDS, a.repeats)
    s = run_dropout_arm(a.device, lengths, PROBS, seeds, 3, reps, out)
    for r in s:
        if r["dropout"] in (0.0, 0.9):
            print(f"N={r['length']:<5d} p={r['dropout']:<4} {r['median_ms']:.4f} ms  speedup {r['speedup']:.3f}")
    if a.device == "cuda":
        try:
            run_gpu_arms((1024,) if a.quick else (1024, 4096, 16384, 65536), (256, 1024), 3 if a.quick else a.repeats, out)
        except ImportError:
            print("flash_attn not installed: window and fused-dropout arms skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
