"""Error against time and memory for the approximate methods' accuracy knob (RQ3 Pareto panel).

# AI-assisted: whole script.

Performer gets more accurate with more random features m; Linformer with a larger projection size k. Both cost
time and memory in proportion. Exact attention (FA2, SDPA flash) is a single point. This script measures all
three at the same N, shape and input scale, so the figure can show whether any setting of an approximation
beats the exact kernel on time at a useful error. Input scale matters: Performer's error is large at q, k
std 1.0 and small at 0.25, so both are measured.

    python -m scripts.pareto_approx --out results_pareto
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from bench import metadata, methods
from bench.timing import measure

DEFAULT_M = (64, 128, 256, 621, 1024, 2048)
DEFAULT_K = (64, 128, 256, 512, 1024)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results_pareto")
    p.add_argument("--n", type=int, nargs="+", default=[4096, 16384])
    p.add_argument("--scales", type=float, nargs="+", default=[0.25, 1.0])
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)
    if a.quick:
        a.n, a.repeats = [1024], 2
    from attention_baselines import get_attention

    meta = metadata.collect(0)
    out = Path(a.out) / metadata.gpu_slug(meta["gpu"])
    out.mkdir(parents=True, exist_ok=True)
    dtype, dev = torch.bfloat16, torch.device("cuda")
    rows = []
    for n in a.n:
        for scale in a.scales:
            gen = torch.Generator(device=dev).manual_seed(0)
            q, k, v, _ = methods.make_qkv("naive", (1, a.heads, n, a.head_dim), dtype, dev, gen, input_scale=scale)
            cands = [("flash_attn", "flash_attn", None, None), ("sdpa_flash", "sdpa_flash", None, None)]
            cands += [(f"performer_m{m}", "performer", "num_features", m) for m in DEFAULT_M]
            cands += [(f"linformer_k{kk}", "linformer", "proj_dim", kk) for kk in DEFAULT_K if kk <= n]
            for label, name, knob, val in cands:
                try:
                    if knob is None:
                        fn = methods.build(name, n, a.head_dim, dev, 0)
                    else:
                        fn = get_attention(name, seq_len=n, head_dim=a.head_dim, device=dev, seed=0, **{knob: val})
                    with torch.no_grad():
                        err = methods.reference_error(fn(q, k, v, causal=False), q, k, v, False, chunked=True)
                    ms = measure(fn, q, k, v, causal=False, backward=False, warmup=2, repeats=a.repeats)
                except Exception as e:  # noqa: BLE001
                    print(f"skip {label} N={n} scale={scale}: {type(e).__name__}: {e}")
                    continue
                med = sorted(m.runtime_ms for m in ms)[len(ms) // 2]
                mem = sorted(m.peak_memory_mb for m in ms)[len(ms) // 2]
                rows.append({"label": label, "method": name, "knob": knob or "", "value": val or "", "N": n,
                             "input_scale": scale, "runtime_ms_median": round(med, 4),
                             "runtime_ms_min": round(min(m.runtime_ms for m in ms), 4),
                             "runtime_ms_max": round(max(m.runtime_ms for m in ms), 4),
                             "peak_memory_mb": round(mem, 2), "rel_fro": err["rel_fro"], "max_abs": err["max_abs"],
                             "gpu": meta["gpu"], "git_commit": meta["git_commit"]})
                print(f"ok {label:18s} N={n:<6d} scale={scale:<5} {med:9.3f} ms  err {err['rel_fro']:.4f}", flush=True)
                torch.cuda.empty_cache()
    path = out / "pareto.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
