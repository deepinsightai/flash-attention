#!/usr/bin/env bash
# AI-assisted: one A100 session for RQ2 kernel calibration. Run from the unpacked package:
#     bash scripts/a100_rq2_session.sh 2>&1 | tee session.log
# Stages (each logged under session/):
#   1  environment (FA2 venv) + all tests             scripts/lambda_setup.sh
#   2  official FlashAttention-1 build, separate venv  (background, overlaps stage 3)
#   3  Triton autotuning                               scripts/tune_triton.py -> configs/tuning/<gpu>.json
#   4  correctness re-check with the tuned configs     tests/test_triton_attn.py + scripts/cross_check.py
#   5  timed comparison sweeps, B=1, H=128, d=128, 10 repeats
#        5a BF16: triton_naive, triton_rabe_staats, triton_fa1, triton_fa2, flash_attn (official FA2)
#        5b BF16: flash_attn_v1 (official FA1) and triton_fa1, in the FA1 venv
#        5c FP16: tutorial_fa2 (official Triton tutorial), triton_fa2, flash_attn
#   6  bundle results into ~/rq2-results.tar.gz
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p session
T0=$(date +%s)
stamp() { echo "=== [$(( ($(date +%s) - T0) / 60 )) min] $*"; }
export PATH="$HOME/.local/bin:$PATH"
# QUICK=1: small grids/sizes to test the flow (e.g. in WSL); SKIP_FA1=1: skip the FA1 build
QUICK="${QUICK:-0}"; SKIP_FA1="${SKIP_FA1:-0}"
FA1_JOBS=$(( $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) / 7 ))
[ "$FA1_JOBS" -lt 1 ] && FA1_JOBS=1; [ "$FA1_JOBS" -gt 16 ] && FA1_JOBS=16

HEADS=128; [ "$QUICK" = 1 ] && HEADS=16
stamp "1 setup"
bash scripts/lambda_setup.sh > session/1_setup.log 2>&1 || { echo "setup failed, see session/1_setup.log"; tail -30 session/1_setup.log; }
grep -E "^(gpu|torch_version|triton_version|flash_attn_version|git_commit):" session/1_setup.log
grep -E "passed|failed|FAIL" session/1_setup.log | tail -4

stamp "2 FA1 build (background, MAX_JOBS=$FA1_JOBS)"
FA1_PID=""
if [ "$SKIP_FA1" = 1 ]; then echo "skipped (SKIP_FA1=1)"; else
(
  set -e
  [ -x "$HOME/fa1-venv/bin/python" ] || uv venv --python 3.12 "$HOME/fa1-venv"
  source "$HOME/fa1-venv/bin/activate"
  uv pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
  uv pip install -r requirements.txt pip setuptools wheel packaging ninja psutil einops
  CUDA_HOME=""
  for c in /usr/local/cuda-12.8 /usr/local/cuda; do [ -x "$c/bin/nvcc" ] && { CUDA_HOME=$c; break; }; done
  if [ -z "$CUDA_HOME" ] && command -v nvcc >/dev/null; then
    CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
  fi
  VER=$([ -n "$CUDA_HOME" ] && "$CUDA_HOME/bin/nvcc" --version | grep -oP 'release \K[0-9]+' || echo 0)
  if [ "$VER" -lt 12 ]; then
    echo "no usable nvcc (found major $VER); installing CUDA 12.8 toolkit"
    REL=$(lsb_release -rs | tr -d .)
    wget -q "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${REL}/x86_64/cuda-keyring_1.1-1_all.deb" -O /tmp/kr.deb
    sudo dpkg -i /tmp/kr.deb >/dev/null && sudo apt-get update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-toolkit-12-8 >/dev/null
    CUDA_HOME=/usr/local/cuda-12.8
  fi
  export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
  echo "CUDA_HOME=$CUDA_HOME"; nvcc --version | tail -1
  MAX_JOBS=$FA1_JOBS python -m pip install --no-build-isolation --no-cache-dir "flash-attn==1.0.9"
  python -c "import flash_attn; print('flash_attn', flash_attn.__version__)"
) > session/2_fa1_build.log 2>&1 &
FA1_PID=$!
fi

source "$HOME/bench-venv/bin/activate"
stamp "3 tuning"
python -m scripts.tune_triton $([ "$QUICK" = 1 ] && echo --quick) 2>&1 | grep -vE "Warning|warn" | tee session/3_tuning.log

stamp "4 correctness with tuned configs"
python -m pytest tests/test_triton_attn.py -q -p no:cacheprovider 2>&1 | tail -3 | tee session/4_tests.log
python -m scripts.cross_check --heads $HEADS --n 1024 2>/dev/null | tee -a session/4_tests.log
python -m scripts.cross_check --dtype fp16 --heads $HEADS --n 1024 --methods tutorial_fa2 triton_fa2 flash_attn \
  2>/dev/null | tee -a session/4_tests.log

NS="1024 2048 4096 8192 16384"; REPS=10
if [ "$QUICK" = 1 ]; then NS="1024 2048"; REPS=3; fi
COMMON="--batch 1 --heads $HEADS --head-dim 128 --n $NS --repeats $REPS --warmup 3 --mask both --pass-type both"
stamp "5a BF16 sweep"
python -m bench.sweep --methods triton_naive triton_rabe_staats triton_fa1 triton_fa2 flash_attn \
  $COMMON --dtype bf16 --check-error --error-max-n 2048 2>&1 | grep -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/5a.log

stamp "5c FP16 sweep (tutorial is FP16-only; its backward is causal-only, so non-causal fwd+bwd is logged as FAIL)"
python -m bench.sweep --methods tutorial_fa2 triton_fa2 flash_attn \
  $COMMON --dtype fp16 --check-error --error-max-n 2048 2>&1 | grep -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/5c.log

stamp "5b FA1: waiting for build"
[ -n "$FA1_PID" ] && { wait $FA1_PID; echo "FA1 build exit $?"; tail -3 session/2_fa1_build.log; }
if "$HOME/fa1-venv/bin/python" -c "import flash_attn, sys; sys.exit(0 if flash_attn.__version__.startswith('1.') else 1)" 2>/dev/null; then
  source "$HOME/fa1-venv/bin/activate"
  python -m scripts.cross_check --heads $HEADS --n 1024 --methods flash_attn_v1 triton_fa1 2>/dev/null | tee session/5b_check.log
  python -m bench.sweep --methods flash_attn_v1 triton_fa1 $COMMON --dtype bf16 --check-error --error-max-n 2048 \
    --out-dir results_fa1venv 2>&1 | grep -E "^(ok|OOM|FAIL|GPU|skip)" | tee session/5b.log
  deactivate
else
  echo "FA1 not available; see session/2_fa1_build.log"
fi

stamp "6 bundle"
tar -czf "$HOME/rq2-results.tar.gz" session configs/tuning results results_fa1venv 2>/dev/null
ls -la "$HOME/rq2-results.tar.gz"
stamp "done"
