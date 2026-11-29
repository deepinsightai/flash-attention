"""GPU timing and peak-memory measurement for one attention call.

Each repeat is timed with CUDA events after a synchronize, so host launch overhead and
other streams do not leak in. Peak memory is the extra memory beyond the live inputs
(q, k, v and the output gradient), measured per repeat with reset_peak_memory_stats.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch


class TimeBudgetExceeded(RuntimeError):
    """The first warm-up call predicts that this configuration would exceed the per-config time limit."""


@dataclass
class Measurement:
    runtime_ms: float
    peak_memory_mb: float


# AI-assisted: `mode` adds "backward" (backward call alone: the forward runs outside the timed
# region and its autograd graph is kept, then only `out.backward` is timed and its peak memory
# is measured above the memory live after the forward). `backward=True` still means forward + backward.
def _call(fn: Callable, q, k, v, causal: bool, grad_out, backward: bool, leaves=None):
    if backward:
        out = fn(q, k, v, causal=causal)
        out.backward(grad_out)
        for t in leaves or (q, k, v):  # Clear the leaf tensors (inputs may be views)
            t.grad = None
        return out
    with torch.no_grad():
        return fn(q, k, v, causal=causal)


def measure(
    fn: Callable,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    backward: bool,
    warmup: int,
    repeats: int,
    leaves=None,
    mode: str | None = None,
    max_total_s: float | None = None,
) -> list[Measurement]:
    """Run warm-up iterations, then `repeats` timed iterations. Raises torch.OutOfMemoryError on OOM.

    mode: "forward" | "backward" | "forward_backward" (default from `backward`).
    max_total_s: if the first warm-up call predicts (warmup + repeats) calls would take longer than this,
    raise TimeBudgetExceeded before spending the GPU time.
    """
    mode = mode or ("forward_backward" if backward else "forward")
    needs_grad = mode != "forward"
    grad_out = torch.randn_like(q) if needs_grad else None
    if mode == "backward":
        return _measure_backward(fn, q, k, v, causal, grad_out, warmup, repeats, leaves, max_total_s)
    for i in range(warmup):
        t0 = time.perf_counter()
        _call(fn, q, k, v, causal, grad_out, needs_grad, leaves)
        if i == 0:
            torch.cuda.synchronize()
            _check_budget(time.perf_counter() - t0, warmup + repeats, max_total_s)
    results: list[Measurement] = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = _call(fn, q, k, v, causal, grad_out, needs_grad, leaves)
        end.record()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        results.append(Measurement(start.elapsed_time(end), peak / 2**20))
        del out
    return results


def _check_budget(first_call_s: float, n_calls: int, max_total_s: float | None) -> None:
    if max_total_s is not None and first_call_s * n_calls > max_total_s:
        raise TimeBudgetExceeded(f"first call {first_call_s:.2f} s x {n_calls} calls > {max_total_s} s")


def _measure_backward(fn, q, k, v, causal, grad_out, warmup, repeats, leaves, max_total_s):
    """Time `out.backward(grad_out)` alone; the forward (and its saved tensors) is outside the timed region."""
    results: list[Measurement] = []
    for i in range(warmup + repeats):
        out = fn(q, k, v, causal=causal)  # grad mode on: the inputs are leaves with requires_grad
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        out.backward(grad_out)
        end.record()
        torch.cuda.synchronize()
        if i == 0:
            _check_budget(time.perf_counter() - t0, warmup + repeats, max_total_s)
        peak = torch.cuda.max_memory_allocated() - base
        if i >= warmup:
            results.append(Measurement(start.elapsed_time(end), peak / 2**20))
        for t in leaves or (q, k, v):
            t.grad = None
        del out
    return results
