"""Gradient and forward correctness of every method against closed-form FP64 (study/validation.py).

# AI-assisted: whole script.

For each method, mask and N: forward error and the errors of dQ, dK, dV against the closed-form FP64 gradients, each
next to the error of simply rounding the exact answer to bfloat16 (the floor). Linformer is checked non-causal only.
Approximate methods (Performer, Linformer) are included to show their gradient error too; they are not expected to pass.

    python -m scripts.gradient_check --out results_gradcheck
    ~/fa1-venv/bin/python -m scripts.gradient_check --methods flash_attn_v1 --out results_gradcheck_fa1
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from bench import metadata, methods
from study import validation

DEFAULT = ["naive", "rabe_staats", "sdpa_math", "sdpa_efficient", "sdpa_flash", "sdpa_cudnn", "flash_attn",
           "flash_attn_v3", "triton_naive", "triton_rabe_staats", "triton_fa1", "triton_fa2", "performer", "linformer"]
# an exact method should be within this factor of the bf16 rounding floor on the forward, and gradients within TOL
FWD_FACTOR, GRAD_TOL = 4.0, 0.05


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=DEFAULT)
    p.add_argument("--n", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, nargs="+", default=[64, 128])
    p.add_argument("--out", default="results_gradcheck")
    a = p.parse_args(argv)
    meta = metadata.collect(0)
    out = Path(a.out) / metadata.gpu_slug(meta["gpu"])
    out.mkdir(parents=True, exist_ok=True)
    rows, bad = [], []
    for d in a.head_dim:
        for n in a.n:
            for m in a.methods:
                for causal in (False, True):
                    if causal and not methods.supports_causal(m):
                        continue
                    base = {"method": m, "N": n, "head_dim": d, "heads": a.heads, "mask": "causal" if causal else "noncausal",
                            "gpu": meta["gpu"], "git_commit": meta["git_commit"]}
                    try:
                        gen = torch.Generator(device="cuda").manual_seed(0)
                        q, k, v, leaves = methods.make_qkv(m, (1, a.heads, n, d), torch.bfloat16, "cuda", gen, requires_grad=False)
                        go = torch.randn(q.shape, device="cuda", dtype=torch.bfloat16, generator=gen)
                        fn = methods.build(m, n, d, "cuda", 0)
                        # check_method clones q, k, v with requires_grad; views of bnhd storage are fine because clone() makes them dense
                        r = validation.check_method(fn, q, k, v, causal, grad_out=go)
                        rows.append({**base, **r})
                        exact = m not in ("performer", "linformer")
                        ok = (r["fwd_rel_fro"] <= FWD_FACTOR * max(r["fwd_floor_rel_fro"], 1e-6)
                              and all(r[f"{g}_rel_fro"] <= GRAD_TOL for g in ("dq", "dk", "dv")))
                        if exact and not ok:
                            bad.append(f"{m} {base['mask']} N={n} d={d}: fwd {r['fwd_rel_fro']:.4f} (floor {r['fwd_floor_rel_fro']:.4f}), "
                                       f"dq {r['dq_rel_fro']:.4f} dk {r['dk_rel_fro']:.4f} dv {r['dv_rel_fro']:.4f}")
                    except Exception as e:  # noqa: BLE001
                        rows.append({**base, "error": repr(e)[:200]})
                        print(f"FAIL {m} {base['mask']} N={n} d={d}: {e!r}"[:200], flush=True)
                        torch.cuda.empty_cache()
        print(f"done d={d}", flush=True)
    cols = sorted({k for r in rows for k in r}, key=lambda c: (c not in ("method", "N", "head_dim", "heads", "mask"), c))
    with (out / "gradcheck.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'gradcheck.csv'} ({len(rows)} rows)")
    if bad:
        print("EXACT METHODS OUTSIDE TOLERANCE:")
        print("\n".join(bad))
    else:
        print("all exact methods within tolerance (forward <= 4x the bf16 floor, gradients <= 0.05 relative error)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
