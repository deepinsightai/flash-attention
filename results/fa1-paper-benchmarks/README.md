# FA1 paper benchmark tables and comparison with our A100 data

Purpose: check our A100 results against Dao et al., "FlashAttention: Fast and Memory-Efficient Exact
Attention with IO-Awareness" (NeurIPS 2022, arXiv:2205.14135), Appendix E.6, Tables 9 to 21.
Context and decisions: `..\group-project-harness\docs\HANDOFF_AI_AGENT.md`.

| File | What it is |
| --- | --- |
| `2205.14135.pdf` | The paper. |
| `fulltext.txt` | Text extracted from the PDF. |
| `extract_and_plot.py` | Parses Tables 9 to 21 with `pypdf` into `fa1_paper_tables_9_21.csv` (1,560 values; "-" stored as empty) and draws the paper-only plots. |
| `fa1_paper_tables_9_21.csv` | The extracted tables (columns: table, quantity, pass, condition, method, category, N, value). |
| `compare_ours.py` | Compares shape-independent quantities with our data in `..\a100-session-2026-11-14\final\bench`: TFLOPS at large N, scaling exponents, ratios between methods. FLOPs: forward 4 x B x H x N^2 x d, backward 2.5x forward, causal halves both. |
| `fig3_style_runtime_memory.png`, `runtime_all_methods_by_pass.png`, `runtime_fwd_bwd_by_condition.png`, `speedup_vs_baselines.png` | Plots. |

Run (Windows Python with pandas, matplotlib, pypdf):

```powershell
cd <local>\fa1-paper-benchmarks
python extract_and_plot.py
python compare_ours.py
```

Why only ratios: the paper uses batch 16, 8 heads, d = 64, FP16, mean of 100 calls; our primary study uses
batch 1, 8 heads, d = 128, BF16, median of 10. Absolute milliseconds are not comparable.

Findings: official FA1 64.7 TFLOPS against the paper's 65.5; memory saving 4.8x, 10.9x, 21.6x against the
paper's 5.7x, 10.6x, 20.4x. Open: our FA2/FA1 speed ratio is 3.4x against about 2x in the FA2 paper.
Next step: run official FA1 at the paper's exact shape on an A100 (planned in the handoff, Section 9).
