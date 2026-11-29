#!/usr/bin/env bash
# AI-assisted: second pass on the same A100 after the fixes. Keeps every earlier result.
#   1  wait for the first Nsight run; keep it as results_ncu_v1_gradaccum (fwd_bwd bytes include
#      gradient accumulation; FA1 backward failed)
#   2  re-tune FA2 (new dK/dV + dQ backward); the previous tuning file is kept as *.v1.json
#   3  correctness (all tests, cross-check incl. official FA1 with bnhd inputs)
#   4  RQ2 sweeps again with the fixed backward -> results_rq2_v2 (+ _fa1venv)
#   5  accuracy sweep over input distributions -> results_accuracy
#   6  Nsight Compute again (fixed grad clearing, FA1 bnhd, new FA2 backward) -> results_ncu
#   7  primary study at 32 heads (extra configuration) -> results_primary_h32
#   8  bundle
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p session
T0=$(date +%s)
stamp() { echo "=== [$(( ($(date +%s) - T0) / 60 )) min] $*"; }
SLUG=nvidia-a100-sxm4-40gb-40gb

stamp "1 waiting for the first Nsight run"
while pgrep -f ncu_rq2.sh >/dev/null; do sleep 15; done
[ -d results_ncu ] && mv results_ncu results_ncu_v1_gradaccum
[ -f ~/ncu.log ] && mv ~/ncu.log ~/ncu_v1_gradaccum.log

source "$HOME/bench-venv/bin/activate"
stamp "2 re-tune ALL groups with the fixed early-stop (first tuning abandoned most candidates)"
cp -n "configs/tuning/$SLUG.json" "configs/tuning/$SLUG.v1.json"
python -u -m scripts.tune_triton 2>&1 | grep --line-buffered -vE "Warning|warn" | tee session/v2_2_tuning.log

stamp "3 correctness"
python -m pytest tests -q -p no:cacheprovider 2>&1 | tail -2 | tee session/v2_3_tests.log
python -m scripts.cross_check --heads 128 --n 1024 2>/dev/null | tee -a session/v2_3_tests.log
deactivate
"$HOME/fa1-venv/bin/python" -m scripts.cross_check --heads 128 --n 1024 --methods flash_attn_v1 2>/dev/null \
  | tee -a session/v2_3_tests.log
source "$HOME/bench-venv/bin/activate"

RQ2="--batch 1 --heads 128 --head-dim 128 --n 1024 2048 4096 8192 16384 --repeats 10 --warmup 3 --mask both --pass-type both"
stamp "4a RQ2 v2 BF16"
python -u -m bench.sweep --methods triton_naive triton_rabe_staats triton_fa1 triton_fa2 flash_attn \
  $RQ2 --dtype bf16 --check-error --error-max-n 2048 --out-dir results_rq2_v2 2>&1 \
  | grep --line-buffered -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/v2_4a.log
stamp "4c RQ2 v2 FP16 vs official Triton tutorial"
python -u -m bench.sweep --methods tutorial_fa2 triton_fa2 flash_attn \
  $RQ2 --dtype fp16 --check-error --error-max-n 2048 --out-dir results_rq2_v2 2>&1 \
  | grep --line-buffered -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/v2_4c.log
deactivate
stamp "4b RQ2 v2 official FA1 (bnhd inputs, forward and backward)"
"$HOME/fa1-venv/bin/python" -u -m bench.sweep --methods flash_attn_v1 $RQ2 --dtype bf16 --check-error \
  --error-max-n 2048 --out-dir results_rq2_v2_fa1venv 2>&1 \
  | grep --line-buffered -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/v2_4b.log
source "$HOME/bench-venv/bin/activate"

stamp "5 accuracy sweep"
python -u -m scripts.accuracy_sweep --heads 8 --n 512 1024 2048 4096 --out results_accuracy 2>&1 \
  | grep --line-buffered -vE "Warning|warn" | tee session/v2_5_accuracy.log
deactivate

stamp "6 Nsight Compute (fixed)"
bash scripts/ncu_rq2.sh 2>&1 | tee session/v2_6_ncu_driver.log

source "$HOME/bench-venv/bin/activate"
stamp "7 primary study at 32 heads (extra configuration)"
python -u -m bench.sweep --methods naive rabe_staats performer linformer sdpa_flash sdpa_efficient sdpa_math flash_attn \
  --batch 1 --heads 32 --head-dim 128 --log2n-min 9 --log2n-max 16 --mask both --pass-type both \
  --repeats 10 --warmup 3 --dtype bf16 --check-error --error-max-n 2048 --out-dir results_primary_h32 2>&1 \
  | grep --line-buffered -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/v2_7_primary_h32.log
for f in results_primary_h32/*/runs.csv; do
  python -m analysis.benchmark_analysis "$f" --output "$(dirname "$f")/analysis" 2>&1 | tail -2
done

stamp "8 bundle"
tar -czf "$HOME/v2-results.tar.gz" session configs/tuning results_* 2>/dev/null
ls -la "$HOME/v2-results.tar.gz"
stamp "V2 DONE"
