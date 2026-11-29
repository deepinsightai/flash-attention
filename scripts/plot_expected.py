"""EXPECTED curves for figures 1 to 7: an analytical A100 model, not measurements.

    python -m scripts.plot_expected --out results/a100-lambda/expected

Each method gets a closed-form cost model built from three things:
  1. hardware specs (A100-SXM4-40GB): 312 TFLOP/s bf16 tensor, 19.5 TFLOP/s fp32 SIMT, 1.555 TB/s HBM, 108 SMs, 40 GB;
  2. algorithm analysis: FLOPs, HBM bytes per attention-matrix element, and live N x N copies, read off the code
     (attention_baselines/*.py, bench/triton_attn/*.py) and the tile sizes in the tuning log;
  3. ASSUMED efficiencies (the EFF table below). These are judgement calls, not fitted to the A100 measurements.

    time = sum over kernels of max(flops / (eta_compute * peak), bytes / (eta_memory * bandwidth)) + launch overheads

Honest limits: the author had already seen the measured curves when writing this, so the model is "informed", not blind.
The tile sizes (Triton FA1 BN = 128 forward, BN = 64 backward) come from the Lambda tuning log. Anything the model cannot
explain from first principles is left as such. Notably the Performer causal backward and the stalled Triton FA2 backward.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot_a100 import MASKS, PASSES, STYLE

# ------------------------------------------------------------------ hardware (A100-SXM4-40GB)
PEAK16, PEAK32, BW = 312e12, 19.5e12, 1.555e12
SMS = 108
CAP = 39.49 * 2**30 * 0.95  # usable bytes (reported 39.49 GiB, 5% allocator headroom)
OP = 10e-6  # PyTorch eager: dispatch + launch per op
KL = 6e-6  # a single fused kernel launch

# ------------------------------------------------------------------ ASSUMED efficiencies
EFF = dict(
    flash_fwd=(0.65, 0.55),   # (non-causal, causal) fraction of bf16 peak; FA2-class kernels reach roughly 50 to 70%
    flash_bwd=(0.55, 0.45),
    effic_fwd=(0.40, 0.35), effic_bwd=(0.30, 0.25),   # cutlass mem-efficient kernel, assumed ~1.6 to 2x slower than FA2
    cublas=0.70,              # large bf16 matmul
    mem=0.85,                 # elementwise / streaming kernels, fraction of HBM bandwidth
    triton_fwd_vs_cuda=0.75,  # Triton FA2 forward reaches ~75% of the CUDA kernel
    triton_bwd_vs_cuda=0.50,  # assumed 2x slower backward (atomic dQ)
    triton_bmm=0.50,          # hand-written Triton bmm vs cuBLAS
    fa1_mem_cuda=0.75,        # CUDA FA1: streaming kernel, one program per (batch, head)
    fa1_mem_triton=0.45,      # Triton FA1: grid = batch*heads (128 programs on 108 SMs) cannot saturate HBM
)


def _util(blocks):  # fraction of the GPU a grid of `blocks` thread blocks can fill
    return 1.0 - math.exp(-blocks / SMS)


def _k(causal, pair):  # pick the (noncausal, causal) element
    return pair[1] if causal else pair[0]


def chunk_pairs(N, qc, kc, causal):
    """Exact (chunk pair count, element count) the Rabe-Staats loops visit."""
    pairs = elems = 0
    for qs in range(0, N, qc):
        qe = min(qs + qc, N)
        for ks in range(0, N, kc):
            if causal and ks > qe - 1:
                break
            ke = min(ks + kc, N)
            pairs += 1
            elems += (qe - qs) * (ke - ks)
    return pairs, elems


# ------------------------------------------------------------------ per-method models: (time_ms, peak_MB above inputs)
def flash_cuda(N, H, d, causal, bwd, wrapper=0.0):
    fl = 4 * N * N * d * H * (0.5 if causal else 1)
    u = _util(N / 128 * H)
    t = max(fl / (_k(causal, EFF["flash_fwd"]) * u * PEAK16), 8 * N * d * H / (0.8 * BW)) + KL + wrapper
    mem = 2 * N * d * H + 4 * N * H
    if bwd:
        t += max(2.5 * fl / (_k(causal, EFF["flash_bwd"]) * u * PEAK16), 28 * N * d * H / (0.8 * BW)) + 3 * KL + wrapper
        mem = 12 * N * d * H + 8 * N * H  # out + fp32 dQ accumulator + dQ, dK, dV
    return t * 1e3, mem / 1e6


def sdpa_efficient(N, H, d, causal, bwd):
    fl = 4 * N * N * d * H * (0.5 if causal else 1)
    u = _util(N / 128 * H)
    t = fl / (_k(causal, EFF["effic_fwd"]) * u * PEAK16) + KL
    mem = 2 * N * d * H + 4 * N * H
    if bwd:
        t += 2.5 * fl / (_k(causal, EFF["effic_bwd"]) * u * PEAK16) + 3 * KL
        mem = 14 * N * d * H + 8 * N * H
    return t * 1e3, mem / 1e6


def _mm(flops, nbytes, eta=None, peak=PEAK16):
    return max(flops / ((eta or EFF["cublas"]) * peak), nbytes / (EFF["mem"] * BW))


def naive_torch(N, H, d, causal, bwd, fp32=False):
    """PyTorch eager (fp32=False) or the SDPA math backend, assumed to upcast to fp32 with fp32 (non-TF32) matmuls."""
    b = 4 if fp32 else 2
    peak = PEAK32 if fp32 else PEAK16
    E = H * N * N
    mm = 2 * N * N * d * H
    el = lambda passes: passes * E * b / (EFF["mem"] * BW)
    # forward: S = QK^T (write), scale (rw), [mask (rw)], softmax (rw), P V (read)
    t = _mm(mm, E * b, peak=peak) + el(2) + (el(2) if causal else 0) + el(2) + _mm(mm, E * b, peak=peak) + 8 * OP
    mem = 2 * E * b + (N * N if causal else 0)
    if bwd:
        # backward: dP = dO V^T (write), dV = P^T dO (read P), softmax bwd (3 passes), mask bwd (rw), scale bwd (rw), dQ, dK (read dS)
        t += 4 * _mm(mm, E * b, peak=peak) + el(3) + (el(2) if causal else 0) + el(2) + 14 * OP
        mem = 4 * E * b + (N * N if causal else 0)
    return t * 1e3, mem / 1e6


def rabe_torch(N, H, d, causal, bwd, qc=1024, kc=4096):
    pairs, el = chunk_pairs(N, qc, kc, causal)
    el *= H
    # per element HBM bytes: bf16 S write 2 + to(fp32) 6 + scale 8 + [mask 8] + amax 4 + sub 8 + exp 8 + sum 4 + P read 4 (fp32 PV)
    stream = (36 + (8 if causal else 0)) * el / (EFF["mem"] * BW)
    pv = 2 * d * el / (0.7 * PEAK32)  # P @ V runs in fp32 (SIMT): P is fp32 and V is cast up
    qk = 2 * d * el / (EFF["cublas"] * PEAK16)
    t = stream + pv + qk + pairs * 25 * OP
    mem = min(N, qc) * min(N, kc) * H * 18 + N * d * H * 4
    if bwd:
        t *= 5.0  # nested checkpointing: forward, outer recompute, inner recompute, then ~2 forward-equivalents of backward
        mem *= 1.25
    return t * 1e3, mem / 1e6


def performer(N, H, d, causal, bwd, m=621):
    # phi(Q), phi(K): matmul (N x d)(d x m) plus ~10 fp32 elementwise passes over N x m; then K^T V and phi(Q) (K^T V)
    el = N * m * H
    t = 2 * (2 * N * d * m * H) / (0.5 * PEAK16) + 2 * 40 * el / (EFF["mem"] * BW) + 2 * (2 * N * m * d * H) / (0.5 * PEAK16) + 25 * OP
    mem = 4 * el * 4
    if causal:  # Python loop over chunks of 128, ~14 small ops per chunk
        t += math.ceil(N / 128) * 14 * (OP + 4e-6)
    if bwd:
        t *= 3.0 if not causal else 3.5
        mem *= 2.5
    return t * 1e3, mem / 1e6


def linformer(N, H, d, causal, bwd, k=256):
    if causal:
        return None
    flops = 8 * N * k * d * H
    nbytes = (2 * N * d + 2 * N * k * 4 // 1) * H * 2 + 6 * N * k * H * 2
    t = max(flops / (0.5 * PEAK16), nbytes / (EFF["mem"] * BW)) + 12 * OP
    mem = 2 * N * k * H * 2 * 2
    if bwd:
        t *= 3.0
        mem *= 2.0
    return t * 1e3, mem / 1e6


# Triton family (bench/triton_attn); tiles from the Lambda tuning log: FA1 fwd (BM, BN) = (32, 128), FA1 bwd = (32, 64)
def triton_naive(N, H, d, causal, bwd):
    E = H * N * N
    mm = 2 * N * N * d * H
    be = EFF["mem"] * BW
    t = _mm(mm, E * 2, EFF["triton_bmm"]) + (E * 4) / be + _mm(mm, E * 2, EFF["triton_bmm"]) + 3 * KL  # S write | S read + P write | P read
    mem = 2 * E * 2
    if bwd:
        t += 4 * _mm(mm, E * 2, EFF["triton_bmm"]) + (E * 6) / be + 8 * KL
        mem = 3 * E * 2
    return t * 1e3, mem / 1e6


def triton_rabe(N, H, d, causal, bwd, qc=1024, kc=4096):
    _, el = chunk_pairs(N, qc, kc, causal)
    el *= H
    fl = 4 * d * el
    t = max(fl / (EFF["triton_bmm"] * PEAK16), 12 * el / (EFF["mem"] * BW)) + 4 * 4 * (N // qc + 1) * KL
    mem = min(N, qc) * min(N, kc) * H * 6 + N * d * H * 2 + 4 * N * H
    if bwd:
        t += max(3 * fl / (EFF["triton_bmm"] * PEAK16), 26 * el / (EFF["mem"] * BW)) + 8 * (N // qc + 1) * KL
        mem = min(N, qc) * min(N, kc) * H * 12 + 3 * N * d * H * 4
    return t * 1e3, mem / 1e6


def triton_fa1(N, H, d, causal, bwd, bn_f=128, bn_b=64):
    f = 0.5 if causal else 1
    eta_m = EFF["fa1_mem_triton"]
    fl = 4 * N * N * d * H * f
    t = max(10 * N * N * d / bn_f * H * f / (eta_m * BW), fl / (0.3 * PEAK16)) + KL
    mem = (4 + 2 + 4 + 4) * N * H * d // 2 + 8 * N * H  # fp32 O accumulator, bf16 output, m, l
    if bwd:
        t += max(12 * N * N * d / bn_b * H * f / (eta_m * BW), 2.5 * fl / (0.3 * PEAK16)) + 3 * KL
        mem = 12 * N * d * H + 8 * N * H
    return t * 1e3, mem / 1e6


def triton_fa2(N, H, d, causal, bwd):
    t, mem = flash_cuda(N, H, d, causal, False)
    t /= EFF["triton_fwd_vs_cuda"]
    if bwd:
        tb, mem = flash_cuda(N, H, d, causal, True)
        t += (tb - flash_cuda(N, H, d, causal, False)[0]) / EFF["triton_bwd_vs_cuda"]
    return t, mem


def cuda_fa1(N, H, d, causal, bwd):
    if bwd:
        return None  # forward only: the measured CUDA FA1 backward runs failed, and no backward model is made for it
    f = 0.5 if causal else 1
    t = 10 * N * N * d / 128 * H * f / (EFF["fa1_mem_cuda"] * BW) + KL
    return t * 1e3, (6 * N * d * H + 8 * N * H) / 1e6


MODELS = {
    "naive": lambda N, H, d, c, b: naive_torch(N, H, d, c, b),
    "sdpa_math": lambda N, H, d, c, b: naive_torch(N, H, d, c, b, fp32=True),
    "rabe_staats": rabe_torch,
    "performer": performer,
    "linformer": linformer,
    "sdpa_efficient": sdpa_efficient,
    "sdpa_flash": lambda N, H, d, c, b: flash_cuda(N, H, d, c, b, wrapper=5e-6),
    "flash_attn": lambda N, H, d, c, b: flash_cuda(N, H, d, c, b, wrapper=25e-6),
    "triton_naive": triton_naive,
    "triton_rabe_staats": triton_rabe,
    "triton_fa1": triton_fa1,
    "triton_fa2": triton_fa2,
    "flash_attn_v1": cuda_fa1,
}


def curve(method, Ns, H, d, causal, bwd):
    """(Ns that fit, time_ms, mem_MB, first N that runs out of memory or None)."""
    xs, ts, ms, oom = [], [], [], None
    for N in Ns:
        r = MODELS[method](N, H, d, causal, bwd)
        if r is None:
            return None
        t, mem = r
        inputs = 3 * N * d * H * 2
        if (mem * 1e6 + inputs) > CAP:
            oom = N
            break
        xs.append(N); ts.append(t); ms.append(mem)
    return np.array(xs), np.array(ts), np.array(ms), oom


# ------------------------------------------------------------------ plotting
BG = "#fbf6e9"
TAG = "EXPECTED: analytical model, not measured data"


def _fig(title, nrows=2, ncols=2, size=(12, 8.5), **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, **kw)
    fig.patch.set_facecolor(BG)
    fig.suptitle(f"{TAG}\n{title}", fontsize=11)
    for ax in np.ravel(axes):
        ax.set_facecolor(BG)
    return fig, axes


def grid_fig(methods, Ns, H, d, key, ylabel, title, path):
    fig, axes = _fig(title, sharex=True)
    for i, pt in enumerate(PASSES):
        for j, mk in enumerate(MASKS):
            ax = axes[i, j]
            for m in methods:
                c = curve(m, Ns, H, d, mk == "causal", pt == "forward_backward")
                if c is None or len(c[0]) == 0:
                    continue
                label, color, ls, marker = STYLE[m]
                y = c[1] if key == "t" else c[2]
                ax.plot(c[0], y, ls, color=color, lw=1.6, label=label)
                if c[3]:
                    ax.plot([c[3]], [y[-1]], "x", color=color, ms=9, mew=2)
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_title(f"{pt.replace('_', ' + ')}, {mk}", fontsize=10)
            ax.set_xlabel("sequence length N"); ax.grid(True, which="both", alpha=0.3)
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=BG); plt.close(fig); print("wrote", path)


def ratio_fig(methods, ref, Ns, H, d, ylabel, title, path):
    fig, axes = _fig(title, sharex=True)
    for i, pt in enumerate(PASSES):
        for j, mk in enumerate(MASKS):
            ax = axes[i, j]
            r = curve(ref, Ns, H, d, mk == "causal", pt == "forward_backward")
            for m in methods:
                c = curve(m, Ns, H, d, mk == "causal", pt == "forward_backward")
                if c is None or len(c[0]) == 0:
                    continue
                n = min(len(c[0]), len(r[0]))
                label, color, ls, marker = STYLE[m]
                ax.plot(c[0][:n], c[1][:n] / r[1][:n], ls, color=color, marker=marker, ms=4, label=label)
            ax.axhline(1, color="k", lw=1)
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_title(f"{pt.replace('_', ' + ')}, {mk}", fontsize=10)
            ax.set_xlabel("sequence length N"); ax.grid(True, which="both", alpha=0.3)
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=BG); plt.close(fig); print("wrote", path)


def accuracy_fig(path):
    Ns = np.array([512, 1024, 2048, 4096])
    u = 2.3e-3  # bf16 output rounding: unit roundoff 2^-8 / sqrt(3) relative RMS, the floor for any bf16 method
    exact = {"sdpa_flash": 1.0, "flash_attn": 1.0, "sdpa_efficient": 1.0, "sdpa_math": 1.0, "rabe_staats": 1.5, "naive": 2.2}
    fig, axes = _fig("Forward accuracy against the FP64 reference (bands: expected order of magnitude)", 1, 2, (12, 4.8), sharey=True)
    for ax, mk in zip(axes, MASKS):
        for m, mult in exact.items():
            label, color, ls, marker = STYLE[m]
            ax.plot(Ns, np.full(4, u * mult), ls, color=color, marker=marker, ms=5, label=label)
        label, color, ls, marker = STYLE["performer"]
        ax.fill_between(Ns, 1, 10, color=color, alpha=0.25); ax.plot(Ns, np.full(4, 3.0), "-", color=color, label=label + " (band)")
        if mk == "noncausal":
            label, color, ls, marker = STYLE["linformer"]
            ax.fill_between(Ns, 3 * np.sqrt(Ns / 512) / 2, 3 * np.sqrt(Ns / 512) * 3, color=color, alpha=0.25)
            ax.plot(Ns, 3 * np.sqrt(Ns / 512), "-", color=color, label=label + " (band, grows ~sqrt N)")
        ax.axhline(1, color="k", lw=0.8, ls=":")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(mk); ax.set_xlabel("sequence length N"); ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("relative Frobenius error"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150, facecolor=BG); plt.close(fig); print("wrote", path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=Path("results/a100-lambda/expected")); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    P = [2**i for i in range(9, 17)]; R = [2**i for i in range(10, 15)]
    prim = ["naive", "sdpa_math", "rabe_staats", "performer", "linformer", "sdpa_efficient", "sdpa_flash", "flash_attn"]
    cfgP = "A100-40GB model, bf16, batch 1, 8 heads, d=128   (x = predicted out of memory)"
    cfgR = "A100-40GB model, bf16, batch 1, 128 heads, d=128   (x = predicted out of memory)"
    grid_fig(prim, P, 8, 128, "t", "runtime (ms)", f"Fig 1 expected: primary runtime\n{cfgP}", a.out / "e1_primary_runtime.png")
    grid_fig(prim, P, 8, 128, "m", "peak memory above inputs (MB)", f"Fig 2 expected: primary memory\n{cfgP}", a.out / "e2_primary_memory.png")
    ratio_fig(["naive", "rabe_staats", "performer", "linformer", "sdpa_efficient"], "flash_attn", P, 8, 128,
              "baseline time / flash-attn time", f"Fig 3 expected: how much faster CUDA FA2 is than each baseline\n{cfgP}", a.out / "e3_primary_flash_speedup.png")
    accuracy_fig(a.out / "e4_primary_accuracy.png")
    rq2 = ["triton_naive", "triton_rabe_staats", "triton_fa1", "triton_fa2", "flash_attn_v1", "flash_attn"]
    grid_fig(rq2, R, 128, 128, "t", "runtime (ms)", f"Fig 5 expected: Triton kernels vs CUDA flash-attn, runtime\n{cfgR}", a.out / "e5_rq2_runtime.png")
    ratio_fig(["triton_naive", "triton_rabe_staats", "triton_fa1", "triton_fa2", "flash_attn_v1"], "flash_attn", R, 128, 128,
              "time / CUDA flash-attn 2 time", f"Fig 6 expected: runtime relative to CUDA FA2 (1 = parity)\n{cfgR}", a.out / "e6_rq2_ratio.png")
    grid_fig(rq2, R, 128, 128, "m", "peak memory above inputs (MB)", f"Fig 7 expected: Triton kernels vs CUDA flash-attn, memory\n{cfgR}", a.out / "e7_rq2_memory.png")


if __name__ == "__main__":
    main()
