"""Per-call overhead: eager launch against a CUDA-graph replay, for small N where launch cost matters (RQ6).

# AI-assisted: whole script.

At N <= 2K the attention kernel itself takes a few microseconds, so the measured time of a call is mostly Python and launch
overhead. A captured CUDA graph removes that, so (eager - graph) estimates the overhead and `graph` approaches the GPU-only time.
Forward only, non-causal, no grad. Each time is the median of `--repeats` runs of `--inner` back-to-back calls divided by `--inner`.

    python -m scripts.call_overhead --out results_overhead
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from bench import clocks, metadata, methods

DEFAULT = ["sdpa_flash", "flash_attn", "sdpa_efficient", "sdpa_cudnn", "triton_fa2", "naive"]


def _time(fn, inner, repeats):
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(inner):
            fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1000.0 / inner)  # microseconds per call
    return sorted(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=DEFAULT)
    p.add_argument("--n", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--inner", type=int, default=50)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--out", default="results_overhead")
    a = p.parse_args(argv)
    meta = metadata.collect(0)
    out = Path(a.out) / metadata.gpu_slug(meta["gpu"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in a.methods:
        for n in a.n:
            try:
                q, k, v, _ = methods.make_qkv(m, (1, a.heads, n, a.head_dim), torch.bfloat16, "cuda")
                fn = methods.build(m, n, a.head_dim, "cuda", 0)
                call = lambda: fn(q, k, v, causal=False)  # noqa: E731
                with torch.no_grad():
                    for _ in range(10):
                        call()
                    torch.cuda.synchronize()
                    eager = _time(call, a.inner, a.repeats)
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            call()
                    torch.cuda.current_stream().wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        call()
                    graph = _time(g.replay, a.inner, a.repeats)
                st = clocks.gpu_state(0)
                med = lambda x: x[len(x) // 2]  # noqa: E731
                rows.append({"method": m, "N": n, "heads": a.heads, "head_dim": a.head_dim, "eager_us": round(med(eager), 3),
                             "graph_us": round(med(graph), 3), "overhead_us": round(med(eager) - med(graph), 3),
                             "eager_min_us": round(eager[0], 3), "eager_max_us": round(eager[-1], 3),
                             "graph_min_us": round(graph[0], 3), "graph_max_us": round(graph[-1], 3),
                             "gpu": meta["gpu"], "git_commit": meta["git_commit"], **st})
                print(f"ok {m:15s} N={n:<6d} eager {med(eager):8.1f} us  graph {med(graph):8.1f} us", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"FAIL {m} N={n}: {type(e).__name__}: {str(e)[:100]}", flush=True)
                rows.append({"method": m, "N": n, "heads": a.heads, "head_dim": a.head_dim, "error": repr(e)[:150]})
            torch.cuda.empty_cache()
    cols = sorted({k for r in rows for k in r}, key=lambda c: (c not in ("method", "N"), c))
    with (out / "overhead.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'overhead.csv'}")


if __name__ == "__main__":
    main()
