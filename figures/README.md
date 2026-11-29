# figures/

Copies of every results figure generated in this project, grouped by study and session. The originals stay where
the scripts write them; the source folder of each group is listed below.

| Folder | Contents | Source folder |
|---|---|---|
| `paper/` | Paper figures. `fig_final_A.pdf` and `fig_final_B.pdf` are the two in the final paper; the others are earlier and per-question versions | `paper/figures/` |
| `a100-2026-11-28/` | A100 primary study: runtime and memory, I/O against engineering, and Nsight HBM traffic (`nsight/`) | `results/a100-session-2026-11-28/` |
| `h100-2026-11-29/` | H100 study: Nsight HBM traffic | `results/h100-session-2026-11-29/final-all/bench/results_ncu/` |
| `a100-2026-11-14/` | Earlier A100 session: one figure per research question, Nsight HBM traffic (`nsight/`) and primary runtime groups (`primary-runtime/`) | `results/a100-session-2026-11-14/final/bench/` |
| `a100-lambda/` | First A100 run, and the expected curves drawn before the runs (`expected/`) | `results/a100-lambda/` |
| `rtx5080-triton/` | Triton family and Triton against PyTorch, RTX 5080 development runs | `results/triton_family/`, `results/triton_vs_pytorch/` |
| `fa1-paper-benchmarks/` | Numbers from the FlashAttention-1 paper replotted next to ours | `results/fa1-paper-benchmarks/` |
| `baselines/` | PyTorch baselines: approximation error and memory | `baselines/results/` |
| `writeup/` | Figures of the earlier write-up | `writeup/figs/` |
| `slides/` | Result plots in the slide deck (three panels and one combined plot per research question) | slide build |
