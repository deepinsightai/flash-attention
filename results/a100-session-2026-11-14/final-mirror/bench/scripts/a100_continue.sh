#!/usr/bin/env bash
# AI-assisted: continue an A100 session after setup and the FA1 build are done
# (scripts/a100_rq2_session.sh stages 1-2). Runs tuning, the RQ2 calibration sweeps, then the
# full primary-study sweep, and bundles everything into ~/rq2-results.tar.gz.
#     nohup setsid bash scripts/a100_continue.sh > ~/continue.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p session
T0=$(date +%s)
stamp() { echo "=== [$(( ($(date +%s) - T0) / 60 )) min] $*"; }
source "$HOME/bench-venv/bin/activate"

stamp "3 tuning (FA1 tuned at N=1024,4096 only)"
python -m scripts.tune_triton 2>&1 | grep -vE "Warning|warn" | tee session/3_tuning.log

stamp "4 correctness with tuned configs"
python -m pytest tests/test_triton_attn.py -q -p no:cacheprovider 2>&1 | tail -3 | tee session/4_tests.log
python -m scripts.cross_check --heads 128 --n 1024 2>/dev/null | tee -a session/4_tests.log
python -m scripts.cross_check --dtype fp16 --heads 128 --n 1024 --methods tutorial_fa2 triton_fa2 flash_attn \
  2>/dev/null | tee -a session/4_tests.log

# RQ2 calibration: kernel-level, batch 1 x 128 heads so every kernel fills the GPU
RQ2="--batch 1 --heads 128 --head-dim 128 --n 1024 2048 4096 8192 16384 --repeats 10 --warmup 3 --mask both --pass-type both"
stamp "5a RQ2 BF16 sweep"
python -m bench.sweep --methods triton_naive triton_rabe_staats triton_fa1 triton_fa2 flash_attn \
  $RQ2 --dtype bf16 --check-error --error-max-n 2048 --out-dir results_rq2 2>&1 | grep -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/5a.log
stamp "5c RQ2 FP16 sweep vs official Triton tutorial"
python -m bench.sweep --methods tutorial_fa2 triton_fa2 flash_attn \
  $RQ2 --dtype fp16 --check-error --error-max-n 2048 --out-dir results_rq2 2>&1 | grep -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/5c.log
deactivate

stamp "5b RQ2 official FA1 (separate venv)"
source "$HOME/fa1-venv/bin/activate"
python -m scripts.cross_check --heads 128 --n 1024 --methods flash_attn_v1 2>/dev/null | tee session/5b_check.log
python -m bench.sweep --methods flash_attn_v1 $RQ2 --dtype bf16 --check-error --error-max-n 2048 \
  --out-dir results_rq2_fa1venv 2>&1 | grep -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/5b.log
deactivate

# Primary study (RQ1, RQ3, RQ4, RQ6): parameters as in docs/study-parameters.md
source "$HOME/bench-venv/bin/activate"
stamp "P primary study: B=1, H=8, d=128, BF16, N=512..65536, both masks and passes, 10 repeats"
python -m bench.sweep --methods naive rabe_staats performer linformer sdpa_flash sdpa_efficient sdpa_math flash_attn \
  --batch 1 --heads 8 --head-dim 128 --log2n-min 9 --log2n-max 16 --mask both --pass-type both \
  --repeats 10 --warmup 3 --dtype bf16 --check-error --error-max-n 4096 --out-dir results_primary \
  2>&1 | grep -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/P_primary.log

stamp "analysis on the primary CSV"
for f in results_primary/*/runs.csv; do
  python -m analysis.benchmark_analysis "$f" --output "$(dirname "$f")/analysis" 2>&1 | tail -3 | tee session/P_analysis.log
done

stamp "bundle"
tar -czf "$HOME/rq2-results.tar.gz" session configs/tuning results results_rq2 results_rq2_fa1venv results_primary 2>/dev/null
ls -la "$HOME/rq2-results.tar.gz"
stamp "ALL DONE"
