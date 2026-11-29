# results/

Curated raw outputs of the benchmark sessions: `runs.csv`, OOM and failure tables, manifests, environment records, logs and
Nsight CSV summaries. Every number in the paper traces to these through `results_tables/`.

| Folder | Session |
| --- | --- |
| `a100-session-2026-11-28/` | A100 40 GB primary study |
| `h100-session-2026-11-29/` | H100 PCIe study |
| `a100-session-2026-11-14/` | Earlier A100 session (consistency checks only). `final/` holds the session results; `final-mirror/` is the full copy of the instance, including its helper scripts and the FlashAttention-1 environment freeze. Intermediate snapshots that `final/` supersedes are not kept. |
| `a100-lambda/` | Early A100 run notes and figures |
| `a100-results/`, `colleague-results-20261116/`, `fa1-paper-benchmarks/` | Reference extractions |

## Not in git (too large)

Nsight reports (`*.ncu-rep`, about 3.8 GB) and session snapshot archives (`*.tar.gz`, about 0.95 GB) are kept off GitHub because
several exceed 100 MB. `LARGE_FILES.sha256.txt` lists each one with its size and SHA-256 (relative to `data/raw/` on the
authors' machine) so a hosted copy can be verified.
