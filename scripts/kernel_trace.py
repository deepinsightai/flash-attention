"""Kernel-level trace of one attention call (torch.profiler), to explain the dip in PyTorch naive's speedup near N = 16K.

# AI-assisted: whole script.

Question (from the earlier A100 data): the speedup of FA2 over naive falls from about 3.4x at 8K to 3.0x at 16K and the fitted exponent
of naive's non-causal forward drops (1.27 between 8K and 16K) and then returns to about 2 (2.04 between 16K and 32K), with a tiny IQR.
So it is not noise. A likely cause is a library kernel switch (cuBLAS GEMM algorithm or softmax variant). This script records, for each N,
every CUDA kernel launched by one call, with its name, count and total GPU time, so a switch shows up as a change in kernel names or counts.
Output also includes the time in the matmul-class kernels against the elementwise/softmax ones.

    python -m scripts.kernel_trace --method naive --n 4096 8192 12288 16384 24576 32768 --out results_trace
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from bench import clocks, metadata, methods


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", default="naive")
    p.add_argument("--n", type=int, nargs="+", default=[4096, 8192, 12288, 16384, 24576, 32768])
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--backward", action="store_true")
    p.add_argument("--causal", action="store_true")
    p.add_argument("--out", default="results_trace")
    a = p.parse_args(argv)
    meta = metadata.collect(0)
    out = Path(a.out) / metadata.gpu_slug(meta["gpu"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in a.n:
        try:
            q, k, v, leaves = methods.make_qkv(a.method, (1, a.heads, n, a.head_dim), torch.bfloat16, "cuda",
                                               requires_grad=a.backward)
            fn = methods.build(a.method, n, a.head_dim, "cuda", 0)
            go = torch.randn_like(q)

            def call():
                if a.backward:
                    fn(q, k, v, causal=a.causal).backward(go)
                    for t in leaves:
                        t.grad = None
                else:
                    with torch.no_grad():
                        fn(q, k, v, causal=a.causal)

            for _ in range(5):
                call()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                call()
                torch.cuda.synchronize()
            st = clocks.gpu_state(0)
            total = 0.0
            for e in prof.key_averages():
                if e.device_time_total > 0:
                    total += e.device_time_total
                    rows.append({"method": a.method, "N": n, "mask": "causal" if a.causal else "noncausal",
                                 "pass": "forward_backward" if a.backward else "forward", "kernel": e.key[:110],
                                 "calls": e.count, "gpu_time_us": round(e.device_time_total, 1),
                                 "gpu": meta["gpu"], "git_commit": meta["git_commit"], **st})
            print(f"N={n:<6d} total GPU kernel time {total / 1000:.2f} ms, {sum(1 for r in rows if r['N'] == n)} distinct kernels", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL N={n}: {type(e).__name__}: {str(e)[:100]}")
        torch.cuda.empty_cache()
    path = out / f"trace_{a.method}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
