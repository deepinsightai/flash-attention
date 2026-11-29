"""Accuracy of every method against the FP64 reference under several input distributions (RQ3).

# AI-assisted: whole script.

Why: i.i.d. N(0, 1) inputs are the worst case for the approximate methods. Performer's estimator
variance grows like exp(||q + k||^2 / sqrt(d)), and random Gaussian keys have no low-rank structure
for Linformer's projection to exploit. Real attention inputs are neither, so accuracy is reported for
several synthetic distributions (the course asks for more than one dataset):

    normal_1      q, k, v ~ N(0, 1)                         (the timing sweeps' inputs)
    normal_0.5    q, k ~ N(0, 0.25), v ~ N(0, 1)            (smaller logits)
    lowrank_16    q, k = Z W / sqrt(16) + 0.1 noise, rank-16 structure shared by q and k
    smooth        q, k, v = cumulative-sum random walk along N, normalized (neighbouring tokens similar)

Approximate methods are also swept over their accuracy knob: Performer num_features m and
Linformer projection size k. Timing is not measured here; values do not change kernel run time.

    python -m scripts.accuracy_sweep --out results_accuracy
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from bench import metadata, methods

DISTS = ("normal_1", "normal_0.5", "lowrank_16", "smooth")


def make_inputs(dist, shape, dtype, gen):
    B, H, N, d = shape
    r = lambda *s: torch.randn(*s, device="cuda", dtype=torch.float32, generator=gen)  # noqa: E731
    if dist == "normal_1":
        q, k, v = r(*shape), r(*shape), r(*shape)
    elif dist == "normal_0.5":
        q, k, v = 0.5 * r(*shape), 0.5 * r(*shape), r(*shape)
    elif dist == "lowrank_16":
        w = r(B, H, 16, d)
        q = r(B, H, N, 16) @ w / 4 + 0.1 * r(*shape)
        k = r(B, H, N, 16) @ w / 4 + 0.1 * r(*shape)
        v = r(*shape)
    elif dist == "smooth":
        def walk():
            x = torch.cumsum(r(*shape), dim=2)
            return (x - x.mean(2, keepdim=True)) / x.std(2, keepdim=True)
        q, k, v = walk(), walk(), walk()
    else:
        raise ValueError(dist)
    return q.to(dtype), k.to(dtype), v.to(dtype)


def variants():
    """(label, method, builder kwargs) for the approximate methods' accuracy knob."""
    from attention_baselines import get_attention

    out = []
    for m in (64, 256, 621, 2048):
        out.append((f"performer_m{m}", "performer", dict(num_features=m), get_attention))
    for k in (64, 256, 1024):
        out.append((f"linformer_k{k}", "linformer", dict(proj_dim=k), get_attention))
        # AI-assisted: deterministic segment-averaging projection; it can exploit smooth inputs, unlike the Gaussian one
        out.append((f"linformer_pool_k{k}", "linformer", dict(proj_dim=k, kind="pooling"), get_attention))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--methods", nargs="+", default=["naive", "rabe_staats", "sdpa_flash", "sdpa_efficient",
                                                    "flash_attn", "triton_naive", "triton_rabe_staats",
                                                    "triton_fa1", "triton_fa2"])
    p.add_argument("--real", default="data/real_qkv_gpt2.pt",
                   help="real Q/K/V from scripts/extract_real_qkv.py ('' to skip)")
    p.add_argument("--out", default="results_accuracy")
    a = p.parse_args(argv)
    from attention_baselines import attention_error, reference_attention

    meta = metadata.collect(0)
    out = Path(a.out) / metadata.gpu_slug(meta["gpu"])
    out.mkdir(parents=True, exist_ok=True)
    cols = ["dist", "label", "method", "mask", "N", "heads", "head_dim", "precision", "rel_fro", "max_abs",
            "mean_abs", "gpu", "git_commit"]
    rows = []

    def evaluate(dist, q, k, v, n, head_dim):
        heads = q.shape[1]
        for causal in (False, True):
            ref = reference_attention(q, k, v, causal=causal)
            cands = [(m, m, None) for m in a.methods] + [(lbl, m, kw) for lbl, m, kw, _ in variants()]
            for label, name, kw in cands:
                if causal and not methods.supports_causal(name):
                    continue
                try:
                    if kw is None:
                        fn = methods.build(name, n, head_dim, "cuda", 0)
                    else:
                        from attention_baselines import get_attention

                        fn = get_attention(name, seq_len=n, head_dim=head_dim, device="cuda", seed=0, **kw)
                    with torch.no_grad():
                        err = attention_error(fn(q, k, v, causal=causal), ref)
                except Exception as e:  # noqa: BLE001
                    print(f"skip {dist} {label} N={n} causal={causal}: {type(e).__name__}")
                    continue
                rows.append({"dist": dist, "label": label, "method": name,
                             "mask": "causal" if causal else "noncausal", "N": n, "heads": heads,
                             "head_dim": head_dim, "precision": "BF16", "rel_fro": err["rel_fro"],
                             "max_abs": err["max_abs"], "mean_abs": err["mean_abs"],
                             "gpu": meta["gpu"], "git_commit": meta["git_commit"]})
        print(f"done {dist} N={n}", flush=True)

    for dist in DISTS:
        for n in a.n:
            gen = torch.Generator(device="cuda").manual_seed(0)
            q, k, v = make_inputs(dist, (1, a.heads, n, a.head_dim), torch.bfloat16, gen)
            evaluate(dist, q, k, v, n, a.head_dim)

    # AI-assisted: real activations (second kind of dataset), written by scripts/extract_real_qkv.py
    if a.real and Path(a.real).exists():
        blob = torch.load(a.real)
        qkv = blob["qkv"]  # [layers, 3, heads, N, d], bfloat16
        for li, layer in enumerate(blob["layers"]):
            q, k, v = (qkv[li, j][None].to("cuda") for j in range(3))
            for n in sorted({q.shape[2], q.shape[2] // 2}):
                evaluate(f"{blob['name']}_layer{layer}", q[:, :, :n].contiguous(), k[:, :, :n].contiguous(),
                         v[:, :, :n].contiguous(), n, q.shape[-1])
    elif a.real:
        print(f"WARNING: --real file {a.real} not found; real-data arm skipped")
    with (out / "accuracy.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'accuracy.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
