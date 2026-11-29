"""Error against an FP64 reference at large N, in query chunks.

`attention_baselines.reference_attention` builds the whole N x N FP64 matrix, which limits error checks
to about N = 4K. Here the FP64 attention is computed `chunk` queries at a time, so memory is
O(chunk * N) and error can be measured at the same N as the speed crossovers (16K to 64K).
The metrics match `attention_baselines.attention_error` (rel_fro, max_abs, mean_abs).
"""

# AI-assisted: whole module.

from __future__ import annotations

import math

import torch


def chunked_reference_error(out: torch.Tensor, q, k, v, causal: bool, scale: float | None = None,
                            chunk: int = 512, window: tuple[int, int] | None = None) -> dict[str, float]:
    """Error of `out` ([B, H, N, d]) against exact FP64 attention on (q, k, v) ([B, H, N, d] views ok).

    window=(left, right): each query attends only keys j with i - left <= j <= i + right (FlashAttention's `window_size`
    semantics), so the reference matches a sliding-window kernel. AI-assisted."""
    d = q.shape[-1]
    n_q, n_k = q.shape[2], k.shape[2]
    scale = scale if scale is not None else 1.0 / math.sqrt(d)
    k64, v64 = k.detach().double(), v.detach().double()
    sq_diff = sq_ref = 0.0
    max_abs = 0.0
    sum_abs = 0.0
    count = 0
    with torch.no_grad():
        for s in range(0, n_q, chunk):
            e = min(s + chunk, n_q)
            qc = q[:, :, s:e].detach().double()
            scores = torch.matmul(qc, k64.transpose(-1, -2)) * scale
            if causal:
                rows = torch.arange(s, e, device=q.device)[:, None]
                cols = torch.arange(n_k, device=q.device)[None, :]
                scores = scores.masked_fill(cols > rows, float("-inf"))
            if window is not None:
                rows = torch.arange(s, e, device=q.device)[:, None]
                cols = torch.arange(n_k, device=q.device)[None, :]
                scores = scores.masked_fill((cols < rows - window[0]) | (cols > rows + window[1]), float("-inf"))
            ref = torch.matmul(torch.softmax(scores, dim=-1), v64)
            diff = out[:, :, s:e].detach().double() - ref
            sq_diff += diff.pow(2).sum().item()
            sq_ref += ref.pow(2).sum().item()
            max_abs = max(max_abs, diff.abs().max().item())
            sum_abs += diff.abs().sum().item()
            count += diff.numel()
            del scores, ref, diff
    return {"rel_fro": math.sqrt(sq_diff / sq_ref), "max_abs": max_abs, "mean_abs": sum_abs / count}
