"""Figures that add the teammates' own data to ours (Bahaa, Shaaz, Aneet).

# AI-assisted: whole script.

    python -m scripts.paper_figures_team

Inputs (copied unchanged into teammate_data/ from the teammates' branches and folders, see teammate_data/README.md):
  Bahaa : bahaa_fa1_a100_fp16.csv, bahaa_fa2_a100_fp16.csv (A100-SXM4-80GB, Colab), bahaa_fa4_blackwell_bf16.csv and the SDPA-flash/naive
          pilot on an RTX PRO 6000 Blackwell (values read from his notebook outputs, cells 17 and 32 and 39), bahaa_h100_*.csv (H100, variant not recorded).
  Shaaz : shaaz_approx_error.csv (CPU/GPU sweep, N=1024, d=64, 4 heads, FP32), shaaz_memory_sanity.csv (Tesla T4, fp16, d=64, 8 heads).
  Aneet : aneet_cpu_attention_*.csv (CPU pilot, N=128..1024, FP32, d=64).
Rules kept: teammates' GPUs differ from ours, so only ratios (inside one GPU) and dimensionless exponents are compared across machines.
Absolute times are plotted side by side with the GPU named, never divided.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.paper_figures import flops, stage  # noqa: E402
from scripts.paper_figures_extra import h100_stage, xticks  # noqa: E402
from study import analysis  # noqa: E402

T = Path("teammate_data")

# Bahaa's Blackwell SDPA-flash / naive pilot (RTX PRO 6000, B=1, H=8, d=128, BF16, forward). Values transcribed from notebook outputs
# (blackwell_sdpa_smoke_test.ipynb on origin/bahaa-blackwell-benchmark: cell 17 = sequence sweep, cell 32 = causal, cell 39 = forward+backward).
BW_SWEEP = pd.DataFrame({
    "N": [512, 1024, 2048, 4096, 8192, 16384, 32768],
    "flash_ms": [0.022174, 0.043986, 0.099522, 0.309741, 0.892552, 3.538683, 12.371704],
    "naive_ms": [0.032502, 0.051878, 0.199070, 1.233954, 4.620984, 17.573972, 69.814545]})
BW_CAUSAL = pd.DataFrame({"N": [512, 1024, 2048, 4096, 8192, 16384],
                          "noncausal_ms": [0.019149, 0.043565, 0.098917, 0.309346, 0.893850, 3.538883],
                          "causal_ms": [0.014805, 0.033267, 0.066046, 0.201166, 0.591187, 1.863544]})
BW_FB = pd.DataFrame({"N": [512, 1024, 2048, 4096, 8192, 16384],
                      "forward_ms": [0.019166, 0.043619, 0.099298, 0.308624, 0.895259, 3.387654],
                      "forward_backward_ms": [0.115125, 0.121835, 0.328149, 0.927526, 3.227107, 11.432211]})

OURS = {"A100 (ours)": ("tab:blue", "o"), "H100 PCIe (ours)": ("tab:red", "o"), "RTX PRO 6000 (Bahaa)": ("tab:green", "s"), "H100, variant n/r (Bahaa)": ("tab:orange", "^")}


def team_rq1(root, h, out, tab):
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
    m = pd.read_csv(T / "shaaz_memory_sanity.csv")
    m = m[(~m.causal) & (~m.backward)]
    rows = []
    for me, c, mk in (("naive", "tab:red", "s"), ("rabe_staats", "tab:brown", "<"), ("performer", "tab:purple", "*"), ("linformer", "tab:pink", ">")):
        g = m[(m.method == me) & (m.status == "ok")].sort_values("n")
        k = np.polyfit(np.log(g[g.n >= 4096].n), np.log(g[g.n >= 4096].peak_mib), 1)[0]
        rows.append(dict(method=me, slope_N_ge_4096=k, max_N_ok=int(g.n.max()), gpu="Tesla T4", source="Shaaz"))
        ax[0].plot(g.n, g.peak_mib, color=c, marker=mk, ms=3, lw=1, label=f"{me.replace('_', '-')} (slope {k:.2f})")
    pd.DataFrame(rows).to_csv(tab / "team_shaaz_memory_slopes.csv", index=False)
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("sequence length N")
    ax[0].set_ylabel("peak memory (MiB), forward")
    ax[0].set_title("(a) Shaaz: Tesla T4, fp16, 8 heads, d=64", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=5.5)
    rows = []
    for gpu, s in (("A100 (ours)", analysis.summarize(stage(root, "rq1_S1"))), ("H100 PCIe (ours)", analysis.summarize(h100_stage(h, "lineage_S1")))):
        q = s[(s["mask"] == "noncausal") & (s.pass_type == "forward")].pivot_table(index="N", columns="method", values="median").dropna(subset=["naive", "sdpa_flash"])
        y = q.naive / q.sdpa_flash
        ax[1].plot(y.index, y, color=OURS[gpu][0], marker=OURS[gpu][1], ms=3, lw=1, label=gpu)
        rows += [dict(gpu=gpu, N=n, naive_over_sdpa_flash=v) for n, v in y.items()]
    y = BW_SWEEP.naive_ms / BW_SWEEP.flash_ms
    ax[1].plot(BW_SWEEP.N, y, color=OURS["RTX PRO 6000 (Bahaa)"][0], marker="s", ms=3, lw=1, ls="--", label="RTX PRO 6000 (Bahaa)")
    rows += [dict(gpu="RTX PRO 6000 (Bahaa)", N=n, naive_over_sdpa_flash=v) for n, v in zip(BW_SWEEP.N, y)]
    hb = pd.read_csv(T / "bahaa_h100_results.csv")
    ax[1].plot(hb.N, hb.Speedup, color=OURS["H100, variant n/r (Bahaa)"][0], marker="^", ms=3, lw=1, ls="--", label="H100, variant n/r (Bahaa)")
    rows += [dict(gpu="H100 (Bahaa)", N=n, naive_over_sdpa_flash=v) for n, v in zip(hb.N, hb.Speedup)]
    pd.DataFrame(rows).to_csv(tab / "team_naive_over_sdpa_flash_forward.csv", index=False)
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("naive time / SDPA-flash time")
    ax[1].set_title("(b) forward, non-causal, B=1 H=8 d=128 (Bahaa H100: shape n/r)", fontsize=6.5)
    ax[1].legend(frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_team_rq1.pdf")
    plt.close(fig)


def team_lineage(root, h, out, tab):
    fa1 = pd.read_csv(T / "bahaa_fa1_a100_fp16.csv")
    fa2 = pd.read_csv(T / "bahaa_fa2_a100_fp16.csv")
    fa4 = pd.read_csv(T / "bahaa_fa4_blackwell_bf16.csv")
    A = analysis.summarize(stage(root, "rq1_S1"))
    q = A[(A["mask"] == "noncausal") & (A.pass_type == "forward")].pivot_table(index="N", columns="method", values="median")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.4))
    r_b = (fa1.set_index("N").median_ms / fa2.set_index("N").median_ms)
    r_o = (q.flash_attn_v1 / q.flash_attn)
    ax[0].plot(r_o.index, r_o, color="tab:blue", marker="o", ms=3, lw=1, label="ours: A100-40GB, BF16")
    ax[0].plot(r_b.index, r_b, color="tab:green", marker="s", ms=3, lw=1, ls="--", label="Bahaa: A100-80GB, FP16")
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("sequence length N")
    ax[0].set_ylabel("FA1 time / FA2 time (forward)")
    ax[0].set_title("(a) FA2 over FA1, two measurements", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=5.5)
    pd.DataFrame({"N": r_b.index, "bahaa_FA1_over_FA2": r_b.values}).merge(pd.DataFrame({"N": r_o.index, "ours_FA1_over_FA2": r_o.values}), on="N", how="outer").to_csv(tab / "team_fa1_fa2_ratio_two_sources.csv", index=False)

    def tf(df, N, ms):
        return [flops("forward", 1, 8, n, 128, "noncausal") / (x * 1e-3) / 1e12 for n, x in zip(N, ms)]
    for lab, n, ms, c, ls, mk in (("FA1 Bahaa A100-80GB FP16", fa1.N, fa1.median_ms, "tab:green", "--", "x"), ("FA2 Bahaa A100-80GB FP16", fa2.N, fa2.median_ms, "tab:green", "--", "s"),
                                  ("FA1 ours A100-40GB BF16", q.index, q.flash_attn_v1, "tab:blue", "-", "x"), ("FA2 ours A100-40GB BF16", q.index, q.flash_attn, "tab:blue", "-", "o")):
        n = np.asarray(n)
        ms = np.asarray(ms)
        keep = n <= 16384
        ax[1].plot(n[keep], tf(None, n[keep], ms[keep]), ls, color=c, marker=mk, ms=3, lw=1, label=lab)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("forward TFLOP/s")
    ax[1].set_title("(b) absolute throughput, side by side", fontsize=7.5)
    ax[1].legend(frameon=False, fontsize=5)
    sw = BW_SWEEP.set_index("N").flash_ms
    r4 = sw.reindex(fa4.N).values / fa4.median_ms.values
    ax[2].plot(fa4.N, r4, color="tab:green", marker="s", ms=3, lw=1)
    ax[2].axhline(1, color="k", lw=0.7)
    ax[2].set_xscale("log", base=2)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("sequence length N")
    ax[2].set_ylabel("SDPA-flash time / FA4 time")
    ax[2].set_title("(c) Bahaa: Blackwell, FA4 vs SDPA flash", fontsize=7.5)
    pd.DataFrame({"N": fa4.N, "fa4_ms": fa4.median_ms, "sdpa_flash_ms": sw.reindex(fa4.N).values, "sdpa_flash_over_fa4": r4}).to_csv(tab / "team_blackwell_fa4_vs_sdpa.csv", index=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_team_lineage.pdf")
    plt.close(fig)


def team_rq3(root, out, tab):
    a = pd.read_csv(T / "shaaz_approx_error.csv")
    p = pd.read_csv(tab / "rq3_pareto.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5))
    cs = {0.25: "tab:blue", 0.5: "tab:green", 1.0: "tab:red"}
    for sc, c in cs.items():
        g = a[(a.method == "performer") & (a.qk_scale == sc)].groupby("param").rel_fro.mean()
        ax[0].plot(g.index, g.values, color=c, marker="o", ms=3, lw=1, label=f"Shaaz, N=1024, d=64, std {sc}")
        q = p[(p.method == "performer") & (p.N == 16384) & (p.input_scale == sc)].sort_values("value")
        if len(q):
            ax[0].plot(q.value, q.rel_fro, color=c, marker="o", ms=3, lw=1, ls="--", mfc="none", label=f"ours, N=16384, d=128, std {sc}")
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Performer features m")
    ax[0].set_ylabel("relative error vs FP64")
    ax[0].set_title("(a) Performer: two implementations of the test", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=4.8)
    for var, ls, mk in (("gaussian", "-", "o"), ("pooling", "-", "s")):
        for sc, c in cs.items():
            g = a[(a.method == "linformer") & (a.variant == var) & (a.qk_scale == sc) & (a.param < 1024)].groupby("param").rel_fro.mean()
            ax[1].plot(g.index, g.values, ls, color=c, marker=mk, ms=3, lw=1, mfc=c if var == "gaussian" else "none", label=f"Shaaz {var}, std {sc}" if sc in (0.25, 1.0) else None)
    for sc, c in ((0.25, "tab:blue"), (1.0, "tab:red")):
        q = p[(p.method == "linformer") & (p.N == 16384) & (p.input_scale == sc)].sort_values("value")
        ax[1].plot(q.value, q.rel_fro, color=c, marker="x", ms=4, lw=0.8, ls=":", label=f"ours gaussian, N=16384, std {sc}")
    ax[1].axhline(1, color="gray", lw=0.6, ls=":")
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Linformer projection size k")
    ax[1].set_ylabel("relative error vs FP64")
    ax[1].set_title("(b) Linformer: Gaussian vs pooling projection", fontsize=7.5)
    ax[1].legend(frameon=False, fontsize=4.6)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_team_rq3.pdf")
    plt.close(fig)
    s = a.groupby(["method", "variant", "qk_scale", "param"]).rel_fro.agg(["mean", "std"]).reset_index()
    s.to_csv(tab / "team_shaaz_approx_error_summary.csv", index=False)


def team_rq4_rq6(root, h, out, tab):
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4))
    rows = []
    for gpu, s in (("A100 (ours)", analysis.summarize(stage(root, "rq1_S1"))), ("H100 PCIe (ours)", analysis.summarize(h100_stage(h, "lineage_S1")))):
        f = s[(s.method == "sdpa_flash") & (s.pass_type == "forward")].pivot_table(index="N", columns="mask", values="median")
        r = f.causal / f.noncausal
        ax[0].plot(r.index, r, color=OURS[gpu][0], marker=OURS[gpu][1], ms=3, lw=1, label=gpu)
        fb = s[(s.method == "sdpa_flash") & (s["mask"] == "noncausal")].pivot_table(index="N", columns="pass_type", values="median")
        r2 = fb.forward_backward / fb.forward
        ax[1].plot(r2.index, r2, color=OURS[gpu][0], marker=OURS[gpu][1], ms=3, lw=1, label=gpu)
        rows += [dict(gpu=gpu, N=n, causal_over_noncausal=r.get(n, np.nan), fwdbwd_over_fwd=r2.get(n, np.nan)) for n in r.index]
    r = BW_CAUSAL.causal_ms / BW_CAUSAL.noncausal_ms
    r2 = BW_FB.forward_backward_ms / BW_FB.forward_ms
    ax[0].plot(BW_CAUSAL.N, r, color=OURS["RTX PRO 6000 (Bahaa)"][0], marker="s", ms=3, lw=1, ls="--", label="RTX PRO 6000 (Bahaa)")
    ax[1].plot(BW_FB.N, r2, color=OURS["RTX PRO 6000 (Bahaa)"][0], marker="s", ms=3, lw=1, ls="--", label="RTX PRO 6000 (Bahaa)")
    rows += [dict(gpu="RTX PRO 6000 (Bahaa)", N=n, causal_over_noncausal=a, fwdbwd_over_fwd=b) for n, a, b in zip(BW_CAUSAL.N, r, r2)]
    hc = pd.read_csv(T / "bahaa_h100_causal_results.csv")
    hf = pd.read_csv(T / "bahaa_h100_forward_backward.csv")
    ax[0].plot(hc.N, hc.Causal_ms / hc.NonCausal_ms, color=OURS["H100, variant n/r (Bahaa)"][0], marker="^", ms=3, lw=1, ls="--", label="H100, variant n/r (Bahaa)")
    ax[1].plot(hf.N, hf.ForwardBackward_ms / hf.Forward_ms, color=OURS["H100, variant n/r (Bahaa)"][0], marker="^", ms=3, lw=1, ls="--", label="H100, variant n/r (Bahaa)")
    rows += [dict(gpu="H100 (Bahaa)", N=n, causal_over_noncausal=a, fwdbwd_over_fwd=b) for n, a, b in zip(hc.N, hc.Causal_ms / hc.NonCausal_ms, hf.ForwardBackward_ms / hf.Forward_ms)]
    pd.DataFrame(rows).to_csv(tab / "team_mask_and_backward_ratios.csv", index=False)
    ax[0].axhline(0.5, color="gray", ls=":", lw=0.7)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("sequence length N")
    ax[0].set_ylabel("causal time / non-causal time")
    ax[0].set_title("(a) SDPA flash, forward: cost of the mask", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=5)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("sequence length N")
    ax[1].set_ylabel("(forward+backward) / forward time")
    ax[1].set_title("(b) SDPA flash: backward adds", fontsize=7.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_team_rq4.pdf")
    plt.close(fig)


def team_sparsity(root, out, tab):
    cpu = pd.read_csv(T / "aneet_cpu_attention_summary.csv")
    gpu = pd.read_csv(root / "session_a100" / "sparsity" / "dropout_summary.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.35))
    for n, c in ((128, "tab:blue"), (1024, "tab:red")):
        a = cpu[cpu.length == n].sort_values("dropout")
        g = gpu[gpu.length == n].sort_values("dropout")
        ax[0].plot(a.dropout, a.speedup, color=c, marker="o", ms=3, lw=1, label=f"Aneet CPU, N={n}")
        ax[0].plot(g.dropout, g.speedup, color=c, marker="s", ms=3, lw=1, ls="--", mfc="none", label=f"our A100, N={n}")
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].set_xlabel("dropout probability p")
    ax[0].set_ylabel("speedup over p=0")
    ax[0].set_ylim(0.6, 1.1)
    ax[0].set_title("(a) CPU pilot and A100 rerun", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=5)
    for n, c in ((128, "tab:blue"), (1024, "tab:red")):
        a = cpu[cpu.length == n].sort_values("dropout")
        g = gpu[gpu.length == n].sort_values("dropout")
        ax[1].plot(a.dropout, a.dense_deviation_mae, color=c, marker="o", ms=3, lw=1)
        ax[1].plot(g.dropout, g.dense_deviation_mae, color=c, marker="s", ms=3, lw=1, ls="--", mfc="none")
    ax[1].set_xlabel("dropout probability p")
    ax[1].set_ylabel("deviation from dense FP64 (MAE)")
    ax[1].set_title("(b) change caused by dropout", fontsize=7.5)
    for n, c in ((128, "tab:blue"), (1024, "tab:red")):
        a = cpu[cpu.length == n].sort_values("dropout")
        g = gpu[gpu.length == n].sort_values("dropout")
        ax[2].plot(a.dropout, a.matched_mae, color=c, marker="o", ms=3, lw=1)
        ax[2].plot(g.dropout, g.matched_mae, color=c, marker="s", ms=3, lw=1, ls="--", mfc="none")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("dropout probability p")
    ax[2].set_ylabel("error vs FP64 with same mask (MAE)")
    ax[2].set_title("(c) numerical agreement", fontsize=7.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "fig_team_sparsity.pdf")
    plt.close(fig)
    cpu.assign(device="cpu (Aneet)").to_csv(tab / "team_aneet_cpu_vs_gpu_dropout.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/a100-session-2026-11-28")
    ap.add_argument("--h100", default="data/raw/h100-session-2026-11-29")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--tables", default="results_tables")
    a = ap.parse_args()
    root, h, out, tab = Path(a.root), Path(a.h100), Path(a.out) / "figures", Path(a.tables)
    team_rq1(root, h, out, tab)
    team_lineage(root, h, out, tab)
    team_rq3(root, out, tab)
    team_rq4_rq6(root, h, out, tab)
    team_sparsity(root, out, tab)
    print("ok")


if __name__ == "__main__":
    main()
