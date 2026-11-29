# A100 session data, 2026-11-14 (Lambda `gpu_1x_a100_sxm4`, us-east-1)

All data downloaded from the Lambda A100-SXM4-40GB instance `757482b90b5a48d6a301d8ea8561956d`
before it was terminated (about 22:17 local, 2026-11-14; "no running instances" confirmed).
Instance cost about $5.30. Code that ran: `0f72783+working-tree-20261114-2051-v2` on branch
`a teammate-harness` (see `worktree.diff`). Full story, commands and decisions:
`..\group-project-harness\docs\HANDOFF_AI_AGENT.md`.

Do not delete or rewrite anything here. This folder is not in git (about 3.8 GB).

## Archives (SHA-256 computed on this PC, 2026-11-16)

| File | Bytes | SHA-256 | Contents |
| --- | --- | --- | --- |
| `final.tar.gz` | 152,315,180 | a48009d47a9ecbc5b808129b8a59b7b01c9a71afd8744521034dfc4972d65857 | Final bundle: `~/bench` (all results, session logs, code), instance logs, freezes, `nvidia-smi -q`, code hashes. Misses `bench/results_rq2_fa1venv` (bug: `--exclude='*venv*'`). |
| `final-mirror.tar.gz` | 150,659,746 | 391a50953f4a561422b73c4658230672685ffb4fcb763623a3cf8188189c9576 | Mirror of `~/bench` taken slightly earlier; has `results_rq2_fa1venv`; lacks the last runs. |
| `save-data.tar.gz` | 817,858 | add6ea2f493deb713d17241d55b41bb4c83445eff0eb3d5e15a12a287789b935 | Early save of result CSVs. |
| `save-fa1-build.tar.gz` | 73,216,661 | 9b8ff33d7d66ed62a6cd723b1fe2200ffaa23e45edc9d36e23029452488f8be9 | Built official FA1 (`flash-attn` 1.0.9) from `~/fa1-venv`, to avoid a rebuild. |
| `save-triton-cache.tar.gz` | 84,130,473 | 290c041def36aca38d2f7b6e890e76ca94338b77d41ee5dc76c69ca1ac891f3a | `~/.triton` compile cache. |
| `snap-ncu-v1.tar.gz` | 45,143,518 | daaa7735a7e877f605fbe5933e1339ad4de1f8647c5c700771ffaf095564f01d | First Nsight run (gradient-accumulation bug). |
| `snap-ncu-v2.tar.gz` | 104,667,739 | 0ddd8891757aab870f123a9aecda446d864c82a3ce3dfa42a99759fabfae7cca | Corrected Nsight run. |
| `snap-closeout.tar.gz` | 1,860,357 | bbeeb31f41b7a187649ddbedae140b5fa0df0f5ac2a055ab83e9232114888ac5 | Closeout outputs. |
| `snap-v2-tuning.tar.gz` | 67,503 | b38f3e23d1baf9e9f5920449672a849b94afe695b865dcb90b92d4cdc1506666 | Tuning files after the early-stop fix. |
| `snapshot-2033.tar.gz` | 65,325 | 607eb081691ad8caae389d82fd697adea3a32384392362850af4a39589636bfa | Snapshot at 20:33. |
| `bench-venv.freeze.txt` | 1,089 | 95250a3eb3baa0492f03270eff4accfbd1e49d2b9ec0f7f0337f4ce519556c65 | `pip freeze` of `~/bench-venv` (torch 2.8.0, Triton 3.4.0, flash-attn 2.8.3.post2). |
| `fa1-venv.freeze.txt` | 941 | f1a0c9ee02a77733cff7757ef866daa634ff2bf9e8eae9068e2fb8e96becd8ea | `pip freeze` of `~/fa1-venv` (flash-attn 1.0.9). |
| `worktree.diff` | 40,020 | cda2befee2ae5e4513be07a812c78fcbfc0b4ab6313e325b2510976cd5fb5d0e | Uncommitted diff of the local worktree against `0f72783`. |
| `worktree-status.txt` | 1,864 | 2315c93d379dbe26c24aeff8369d77d71ec6fe3ffc78942fdd585d5f5e1f688d | `git status` of the worktree at that time. |

Re-check with PowerShell: `Get-FileHash final.tar.gz -Algorithm SHA256`.

## Extracted folders

| Folder | From | Use |
| --- | --- | --- |
| `final\` | `final.tar.gz` | Newest data. `final\bench\` holds results; `final\*.log` are instance logs; `run_performer.sh` and `step4to6.sh` are the exact late-run commands. |
| `final-mirror\` | `final-mirror.tar.gz` | Only for `bench\results_rq2_fa1venv`. |
| `latest\`, `extracted\`, `extracted_final\`, `extracted_ncu\`, `closeout_quick\` | Earlier snapshots | Intermediate copies; prefer `final\`. |

`scripts/plot_rq_figures.py` reads each results folder from `final\bench` first, then `final-mirror\bench`.

## Result folders and validity (inside `final\bench`)

| Folder | Valid? | Notes |
| --- | --- | --- |
| `results_primary` | Yes | 2,250 runs. Batch 1, 8 heads, d = 128, BF16, N = 512 to 65,536. Performer causal forward+backward rows replaced by the next folder. |
| `results_primary_performer_split` | Yes | Performer causal forward+backward after the `torch.split` fix. |
| `results_rq2` | No | Buggy tuning, old atomic FA2 backward. |
| `results_rq2_v2` | Yes | Fixed tuning and new backward, 128 heads; about 70% complete. |
| `results_rq2_newbwd` | Yes | Triton FA1, Triton FA2, official FA2; forward+backward; 128 heads; both masks; N = 1K to 16K. |
| `final-mirror\bench\results_rq2_fa1venv` | Forward only | Official FA1; forward+backward failed. |
| `results_ncu` | Yes | Nsight HBM bytes, 128 heads, N = 2K and 8K. |
| `results_ncu_v1_gradaccum` | Forward only | Forward+backward bytes include gradient accumulation. |
| `results_ncu_failed_attempt1` | No | Install failed. |
| `closeout\ncu` | Yes | HBM bytes, 8 heads, causal, N = 1K to 16K. |
| `closeout\bwd` | Partly | Full profiles at N = 8192; official FA2 caught only its preprocessing kernel. |
| `configs\tuning\nvidia-a100-sxm4-40gb-40gb.json` | Yes | Tuning used by `results_rq2_v2` and `results_rq2_newbwd`. `.v1.json` is the buggy first tuning. |
| `session\` | Logs | Stage logs. `v2_2_tuning_BUGGY_earlystop.log` and `v2_2_tuning_attempt2_contended.log` are invalid tuning runs, kept for the record. |

Each `runs.csv` row records GPU, driver, CUDA, torch, Triton, code label, timestamp and seed
(schema in `docs/interfaces.md`).
