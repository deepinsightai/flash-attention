# Algorithm or Implementation? Measuring FlashAttention Across Versions, Libraries, and GPUs

COMP 9060 group project (Option B: modern algorithm application), BCIT.
Team: Bahaa A., Shaaz J., Jason F., Aneet K.

We test the claims of FlashAttention (Dao et al., 2022) and its successors against three classical and approximate
baselines (naive attention, Rabe–Staats memory-efficient attention, Linformer and Performer) on one A100 and one H100,
across seven research questions: runtime, throughput and memory (RQ1), I/O-aware tiling against implementation (RQ2),
exact against approximate attention (RQ3), scaling with sequence length and masking (RQ4), the gain of each
FlashAttention version (RQ5), practical limits of adoption (RQ6), and sparsity in the attention weights (RQ7).

- Paper: [`paper/final_paper.pdf`](paper/final_paper.pdf)
- Slides: [`slides/`](slides/)
- Proposal: [`proposal/proposal.pdf`](proposal/proposal.pdf)
- AI use: [`AI_USE.md`](AI_USE.md)

## Repository layout

| Folder | Contents |
|---|---|
| `bench/` | Benchmark harness: method registry (`methods.py`), timing and memory (`timing.py`), accuracy against an FP64 reference (`accuracy.py`), sweeps (`sweep.py`), environment metadata, and our Triton kernels (`triton_attn/`: naive, Rabe–Staats, FlashAttention-1 and -2 forward and backward) |
| `baselines/` | PyTorch baselines: naive, Rabe–Staats, Linformer, Performer, with correctness tests |
| `study/` | Analysis used by the paper: medians, IQR, bootstrap intervals, slopes, cross-checks, sparsity study |
| `validation/`, `analysis/` | Independent FP64 reference, CSV validation and analysis helpers |
| `sparsity_research/` | CPU pilot of attention sparsity (dropout) |
| `bahaa/` | FlashAttention lineage study and the Blackwell SDPA notebook |
| `scripts/` | GPU session runner, Nsight Compute profiling, accuracy sweep, gradient check, tile ablation, figure and table scripts |
| `tests/` | Unit tests for the harness, analysis and Triton kernels |
| `configs/` | Triton tile-size tuning results for the A100 |
| `results/` | Curated raw outputs of each GPU session (CSV, logs, environment records); see [`results/README.md`](results/README.md) |
| `results_tables/` | Aggregated tables behind every number in the paper |
| `data/` | GPT-2 activations (`real_qkv_gpt2.pt`) and the CSVs of the earlier A100 session |
| `figures/` | Every results figure in one place; see [`figures/README.md`](figures/README.md) |
| `paper/`, `proposal/`, `slides/` | Paper (ACM sigconf) source and PDF, proposal, presentation |

## Hardware and software

| Machine | Used for |
|---|---|
| NVIDIA A100-SXM4-40GB (Lambda Cloud) | Primary study, all research questions |
| NVIDIA H100 PCIe 80GB (Lambda Cloud) | FlashAttention-3 and the FlashAttention-2 comparison on Hopper (RQ5, RQ6) |
| NVIDIA RTX PRO 6000 Blackwell (Google Colab Pro+) | Blackwell SDPA and FlashAttention-4 pilot (lineage study) |
| NVIDIA GeForce RTX 5080 | Development and Triton tuning only; no paper numbers |
| CPU | Sparsity pilot (`sparsity_research/`) |

Software for the paper's results: Python 3.12, PyTorch 2.8.0, CUDA 12.8, Triton 3.4.0, `flash-attn` 2.8.3 and 1.0.9,
BF16. Each session folder records its environment (`environment.txt`, `manifest.json` and `*-venv.freeze.txt`).

## Setup

```bash
git clone https://github.com/deepinsightai/flash-attention.git
cd flash-attention
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The official FlashAttention kernels need an NVIDIA GPU (Linux) and are installed separately:

```bash
pip install flash-attn==2.8.3 --no-build-isolation        # FlashAttention-2
bash scripts/build_flash_attn.sh                           # build helper used on the A100
```

FlashAttention-1 (`flash-attn` 1.0.9) uses the same module name as FlashAttention-2, so it goes in its own virtual
environment. FlashAttention-3 (H100 only) is built from the `hopper/` folder of the flash-attention repository; see
`scripts/hopper_fa3_setup.sh`. On a fresh Lambda Cloud instance, `scripts/lambda_setup.sh` does the whole setup and runs
the tests.

## Usage

Run the tests (GPU tests are skipped without CUDA):

```bash
python -m pytest tests -q
(cd baselines && python -m pytest -q)
```

Time a few methods on the current GPU:

```bash
python -m bench.sweep --methods naive rabe_staats performer linformer sdpa_flash --log2n-min 9 --log2n-max 14 \
    --mask both --pass-type all --dtype bf16 --heads 8 --head-dim 128
```

`--input-scale 0.25` sets the standard deviation of q and k; `python -m bench.sweep --help` lists every option.

Run a full GPU session (the stages used for the paper), or list its stages and estimated times first:

```bash
python -m scripts.session --session a100 --list
python -m scripts.session --session a100 --out session_a100 --budget-min 240
python -m scripts.session --session hopper --out session_h100 --budget-min 150
python -m scripts.session --session a100 --quick --out /tmp/q      # short dry run on any GPU
```

## Reproducing the paper

The results tables and both paper figures can be rebuilt from the curated session data in this repository. Run from
the repository root, in this order:

```bash
R=results/a100-session-2026-11-28
H=results/h100-session-2026-11-29
OLD=results/a100-session-2026-11-14/final/bench
MIRROR=results/a100-session-2026-11-14/final-mirror/bench

python -m scripts.paper_figures       --root $R                --out paper --tables results_tables
python -m scripts.paper_figures_extra --root $R --h100 $H      --out paper --tables results_tables
python -m scripts.paper_figures_prev  --root $R --old $OLD     --out paper --tables results_tables
python -m scripts.paper_figures_rq    --root $R --h100 $H --old $OLD --mirror $MIRROR --out paper --tables results_tables
python -m scripts.paper_figures_final --root $R --h100 $H      --out paper --tables results_tables
```

The last script writes `paper/figures/fig_final_A.pdf` and `fig_final_B.pdf`. We checked that the rebuilt tables match
the committed ones up to floating-point rounding. One table, `team_mask_and_backward_ratios.csv`, comes from
`scripts/paper_figures_team.py`, which reads teammates' raw outputs that are not in this repository; it is committed as is. Then build the paper (needs a LaTeX installation with `acmart`):

```bash
cd paper
pdflatex final_paper && bibtex final_paper && pdflatex final_paper && pdflatex final_paper
```

To regenerate the GPT-2 activations: `python -m scripts.extract_real_qkv --out data/real_qkv_gpt2.pt`.

## Datasets

| Dataset | Source | Used in |
|---|---|---|
| Gaussian inputs, q and k standard deviation 1.0 | Generated by `bench/methods.py` with a fixed seed (v always N(0, 1)) | All timing and memory; accuracy |
| Gaussian inputs, q and k standard deviation 0.25 | Same generator, `--input-scale 0.25` | Accuracy of the approximate methods (RQ3) |
| GPT-2 small activations | Q, K, V of layers 0, 5 and 11 of GPT-2 small (124M) on one 1024-token passage of the WikiText-103 test split, extracted by `scripts/extract_real_qkv.py` (Hugging Face `gpt2` and `Salesforce/wikitext`, `wikitext-103-raw-v1`) | Accuracy on real inputs, N = 512 and 1024 (RQ3) |
| Published benchmark numbers | Tables and figures of the FlashAttention papers, transcribed in `results/fa1-paper-benchmarks/` | Comparison with the claims (RQ1, RQ5) |

Timing does not depend on the input values, so the Gaussian inputs are used for every timing; the value distribution
matters only for the error of Linformer and Performer.

## Large files

Two session snapshot archives exceed GitHub's 100 MB file limit and are attached to a release instead:
**[release link to be added]**. Their contents are already extracted in `results/a100-session-2026-11-14/final/` and
`final-mirror/`. Nsight Compute reports (`*.ncu-rep`, about 3.8 GB) are kept off GitHub; their summaries are in each
session's `nsight/` and `results_ncu/` folders. `results/LARGE_FILES.sha256.txt` lists the size and SHA-256 of every
file kept off GitHub.

## Reused code

- Official FlashAttention kernels: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
  (`flash-attn` 1.0.9 and 2.8.3, FlashAttention-3 from `hopper/`), installed as packages.
- PyTorch scaled dot-product attention backends (flash, memory-efficient, cuDNN, math).
- `bench/reference/triton_tutorial_fused_attention_v3_2_0.py`: the fused-attention tutorial of Triton 3.2.0
  (OpenAI kernel team), which our Triton kernels in `bench/triton_attn/` adapt.

## AI Use

AI tools were used in this project. The full statement is in [`AI_USE.md`](AI_USE.md). 

## Team

| Member | Primary responsibility |
|---|---|
| Shaaz J. | Mathematical and algorithmic preliminaries; PyTorch baselines |
| Jason F. | Primary study: benchmark harness, Triton kernels, A100 and H100 sessions, paper |
| Bahaa A. | Lineage study: FlashAttention-1 to -4 across Ampere, Hopper and Blackwell |
| Aneet K. | Validation, analysis and the sparsity study |
