"""Independent numerical validation: FP64 attention, its gradients, and error metrics.

# AI-assisted: whole module. Written from the problem statement, not from the team's earlier
# `validation/reference.py` or `attention_baselines/reference.py`, so the three can be compared.

Reference: out = softmax(scale * q k^T + mask) v, computed in float64 with an explicit row-max shift
(log-sum-exp form) and `einsum`, one (batch, head) slice at a time so memory stays O(N^2) for one head
instead of O(B H N^2). The gradient reference uses the closed-form attention backward, not autograd, so
that a method's autograd (or its hand-written kernel) is checked against an independent derivation:

    P  = softmax(S),  S = scale * q k^T (+ causal mask)
    dV = P^T dO
    dP = dO V^T
    dS = P * (dP - rowsum(dP * P))
    dQ = scale * dS K,  dK = scale * dS^T Q
"""

from __future__ import annotations

import math

import torch


def _scores(q, k, scale, causal):
    s = scale * torch.einsum("qd,kd->qk", q, k)
    if causal:
        n_q, n_k = s.shape
        mask = torch.triu(torch.ones(n_q, n_k, dtype=torch.bool, device=s.device), diagonal=1)
        s = s.masked_fill(mask, float("-inf"))
    return s


def _probs(s):
    m = s.max(dim=-1, keepdim=True).values
    e = torch.exp(s - m)
    return e / e.sum(dim=-1, keepdim=True)


@torch.no_grad()
def attention_fp64(q, k, v, causal=False, scale=None):
    """Exact attention in float64. q, k, v: [B, H, N, d]. Returns [B, H, N, d] float64."""
    q, k, v = (t.detach().double() for t in (q, k, v))
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    out = torch.empty_like(q)
    for b in range(q.shape[0]):
        for h in range(q.shape[1]):
            out[b, h] = _probs(_scores(q[b, h], k[b, h], scale, causal)) @ v[b, h]
    return out


@torch.no_grad()
def attention_grads_fp64(q, k, v, grad_out, causal=False, scale=None):
    """Closed-form (dQ, dK, dV) in float64 for the loss whose output gradient is `grad_out`."""
    q, k, v, g = (t.detach().double() for t in (q, k, v, grad_out))
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    for b in range(q.shape[0]):
        for h in range(q.shape[1]):
            p = _probs(_scores(q[b, h], k[b, h], scale, causal))
            dv[b, h] = p.T @ g[b, h]
            dp = g[b, h] @ v[b, h].T
            ds = p * (dp - (dp * p).sum(dim=-1, keepdim=True))
            dq[b, h] = scale * ds @ k[b, h]
            dk[b, h] = scale * ds.T @ q[b, h]
    return dq, dk, dv


def error_metrics(out, ref):
    """Relative Frobenius error, max and mean absolute error of `out` against `ref` (both cast to float64)."""
    out, ref = out.detach().double(), ref.detach().double()
    diff = out - ref
    return {"rel_fro": (diff.norm() / ref.norm()).item(), "max_abs": diff.abs().max().item(),
            "mean_abs": diff.abs().mean().item()}


def bf16_error_floor(ref):
    """Error of simply rounding the exact answer to bfloat16. A method cannot be expected to beat this by much."""
    return error_metrics(ref.to(torch.bfloat16), ref)


def check_method(fn, q, k, v, causal, grad_out=None):
    """Forward error (and gradient errors if `grad_out` is given) of `fn(q, k, v, causal=...)` against FP64.

    Returns a dict of metrics plus the rounding floor, so a report can say "within 2x of bf16 rounding"."""
    qq, kk, vv = (t.detach().clone().requires_grad_(grad_out is not None) for t in (q, k, v))
    out = fn(qq, kk, vv, causal=causal)
    ref = attention_fp64(q, k, v, causal=causal)
    res = {f"fwd_{k_}": v_ for k_, v_ in error_metrics(out, ref).items()}
    res["fwd_floor_rel_fro"] = bf16_error_floor(ref)["rel_fro"] if q.dtype == torch.bfloat16 else float("nan")
    if grad_out is not None:
        out.backward(grad_out)
        for name, got, want in zip(("dq", "dk", "dv"), (qq.grad, kk.grad, vv.grad),
                                   attention_grads_fp64(q, k, v, grad_out, causal=causal)):
            res[f"{name}_rel_fro"] = error_metrics(got, want)["rel_fro"]
    return res
