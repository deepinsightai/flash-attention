# AI Use

## Tools

- An AI coding assistant.
- ChatGPT (OpenAI).

## Code

| Files | Tool | What it did |
|---|---|---|
| `bench/`, including the Triton kernels in `bench/triton_attn/` | AI coding assistant | Wrote or changed most of the harness and kernels |
| `study/` | AI coding assistant | Wrote the analysis package |
| `scripts/` | AI coding assistant | Wrote or changed the session, profiling, accuracy, figure and table scripts |
| `tests/test_bench.py`, `test_lambda_cloud.py`, `test_session_prework.py`, `test_study.py`, `test_triton_attn.py` | AI coding assistant | Wrote the tests |
| `baselines/attention_baselines/performer.py` | AI coding assistant | Changed the causal mode to use `torch.split` |
| `validation/`, `analysis/benchmark_analysis.py`, `tests/test_analysis.py`, `tests/test_reference.py` | ChatGPT | Drafted the initial code (see `docs/contributions/ANEET_CONTRIBUTION_README.md`) |

The team directed this work, ran the code and reviewed its output. Correctness was checked by tests against an FP64
reference (`validation/reference.py`, `bench/accuracy.py`) and by comparison with the numbers in the FlashAttention
papers (`results/fa1-paper-benchmarks/`).

## Experiments and data

- The AI coding assistant prepared the session plans and the commands run on the rented A100 and H100
  (`scripts/session.py`, `scripts/lambda_setup.sh`, `scripts/a100_*.sh`, `scripts/hopper_fa3_setup.sh`), and checked
  the downloaded data against the SHA-256 manifests (`results/LARGE_FILES.sha256.txt`). The team ran the sessions.
- Data in `results/` and `results_tables/` comes from
  measured runs of the scripts in this repository.

## Analysis

The AI coding assistant wrote the code that computes the medians, interquartile ranges, bootstrap intervals, slopes
and ratios (`study/analysis.py`, `scripts/paper_figures*.py`), and flagged numbers that disagreed with the published
papers.

## Paper (`paper/`)

The AI coding assistant wrote first drafts of the paper's sections. A team member reviewed and revised the wording over many iterations. The team is able to discuss and explain in detail parts that they worked on. 

## Literature (`paper/references.bib`)

The AI coding assistant checked bibliography entries against their arXiv pages and summarized the source papers.

## Slides (`slides/`)

The AI coding assistant built the slide deck (a build script, diagrams and plots from our data) and step-by-step HTML
animations of the algorithms, from the team's instructions and revisions.

## Documentation

The AI coding assistant drafted `README.md`, `results/README.md`, `figures/README.md` and this statement.
