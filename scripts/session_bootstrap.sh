#!/usr/bin/env bash
# AI-assisted
# First command on a fresh Lambda instance. Builds the environment for scripts/session.py without
# spending GPU minutes on avoidable work.
#
#   bash scripts/session_bootstrap.sh a100  [~/uploads]     # Ampere: bench-venv + restored FA1 venv
#   bash scripts/session_bootstrap.sh hopper                # Hopper: bench-venv + FA3 build in the background
#
# What it avoids:
#   * the official FA1 source build (about 80 minutes). A prebuilt copy from the 2026-11-14 session
#     (save-fa1-build.tar.gz, built against torch 2.8.0+cu128, Python 3.12) is unpacked into ~/fa1-venv.
#     If it is missing or fails the import check, the script says so and stops; it does not silently compile.
#   * Triton recompiles: ~/.triton is restored from save-triton-cache.tar.gz when present (A100 only).
# FA3 (Hopper) has no prebuilt wheel. Its source build starts in the background immediately and the
# session's CUDA/Triton stages can run while it compiles (the hopper preflight waits for it).
set -euo pipefail
KIND="${1:?usage: session_bootstrap.sh a100|hopper [upload-dir]}"
UP="${2:-$HOME/uploads}"
cd "$(dirname "$0")/.."
mkdir -p session_logs
stamp() { echo "=== $(date +%T) $*"; }

stamp "environment record"
nvidia-smi -q > "session_logs/nvidia-smi-q.txt"
git rev-parse --short HEAD 2>/dev/null > session_logs/git-head.txt || true
[ -f COMMIT ] || (git rev-parse --short HEAD 2>/dev/null || echo "no-git") > COMMIT

stamp "bench-venv (torch 2.8.0 cu128, flash-attn 2.8.3.post2, Triton 3.4, tests, FP64 cross-check)"
bash scripts/lambda_setup.sh --no-tests 2>&1 | tee session_logs/setup.log
export PATH="$HOME/.local/bin:$PATH"   # uv, installed by lambda_setup.sh`nsource "$HOME/bench-venv/bin/activate"
uv pip freeze > session_logs/bench-venv.freeze.txt

if [ "$KIND" = "a100" ]; then
  stamp "official FA1 venv from the saved build"
  if [ ! -x "$HOME/fa1-venv/bin/python" ]; then
    uv venv --python 3.12 "$HOME/fa1-venv"
    # shellcheck disable=SC1091
    source "$HOME/fa1-venv/bin/activate"
    uv pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
    uv pip install einops numpy ninja
    deactivate
  fi
  if [ -f "$UP/save-fa1-build.tar.gz" ]; then
    tar -xzf "$UP/save-fa1-build.tar.gz" -C "$HOME"
  fi
  "$HOME/fa1-venv/bin/python" - <<'PY' || { echo "FA1 import failed. Build it from source (slow) or fix the tarball before running the session."; exit 1; }
import flash_attn, torch
assert flash_attn.__version__.startswith("1."), flash_attn.__version__
import flash_attn_cuda  # the compiled extension
print("official FA1", flash_attn.__version__, "with torch", torch.__version__)
PY
  [ -f "$UP/save-triton-cache.tar.gz" ] && tar -xzf "$UP/save-triton-cache.tar.gz" -C "$HOME" && stamp "restored ~/.triton cache"
else
  stamp "FA3 build (background); log: session_logs/fa3_build.log"
  nohup setsid bash scripts/hopper_fa3_setup.sh > session_logs/fa3_build.log 2>&1 < /dev/null &
  echo "FA3 build started (pid $!). Check: tail -f session_logs/fa3_build.log"
fi

source "$HOME/bench-venv/bin/activate"   # the FA1 block above deactivated it`nstamp "unit tests"
python -m pytest tests -q -p no:cacheprovider -x 2>&1 | tail -3 | tee session_logs/tests.log
stamp "bootstrap done. Next: python -m scripts.session --session $KIND --list"
