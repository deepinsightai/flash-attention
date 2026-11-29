#!/usr/bin/env bash
# Close-out session for the primary study on the A100. Run from the repo root on the A100 box:
#
#     bash scripts/a100_closeout.sh 2>&1 | tee closeout.log
#     STAGES="ncu" bash scripts/a100_closeout.sh          # run only some stages
#     QUICK=1 bash scripts/a100_closeout.sh               # tiny sizes, to test the flow first
#
# Stages (default: all, about 60 to 90 minutes on one A100):
#   env     record GPU, clocks, versions and the exact git state (commit or stash first, so results are reproducible)
#   ncu     fix Nsight Compute, then measure HBM traffic vs N for the Triton methods and CUDA flash-attn
#           -> answers "is the speedup IO-awareness or engineering" on the study GPU
#   decomp  same-shape runtimes for PyTorch Rabe-Staats, Triton Rabe-Staats, Triton FA2, CUDA flash-attn
#           -> splits the gap into engineering, IO-awareness and kernel quality
#   extend  push N past 64K for the flash methods and approximate baselines (max-N-before-OOM)
#   bwd     Nsight Compute "full" profile of the FA2 / FA1 / CUDA backward kernels (why is Triton FA2 backward slow)
# Output: ./closeout/ and ./closeout.tar.gz
#
# Why the previous ncu stage failed on Lambda: `apt-get install nsight-compute` hit a 404 on a stale Ubuntu mirror,
# ncu never installed, and the script then ran an empty command. This version installs from NVIDIA's CUDA repo
# (or uses the copy that ships with the CUDA toolkit), then smoke-tests the byte counters before the sweep.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-closeout}"; QUICK="${QUICK:-0}"
STAGES="${STAGES:-env ncu decomp extend bwd}"
VENV="${VENV:-$HOME/bench-venv}"
mkdir -p "$OUT"/{logs,ncu,decomp,extend,bwd}
T0=$(date +%s)
stamp() { echo "=== [$(( ($(date +%s) - T0) / 60 )) min] $*"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
[ -f "$VENV/bin/activate" ] || { echo "no venv at $VENV (set VENV=...)"; exit 1; }
source "$VENV/bin/activate"
export PATH="$HOME/.local/bin:$PATH"

# ---------------------------------------------------------------------------------------------- env
if has env; then
  stamp "env"
  {
    nvidia-smi -L
    nvidia-smi --query-gpu=name,memory.total,clocks.sm,clocks.max.sm,clocks.mem,persistence_mode,power.limit --format=csv
    python - <<'EOF'
import torch, triton
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
try:
    import flash_attn; print("flash_attn", flash_attn.__version__)
except Exception as e: print("flash_attn missing:", e)
EOF
    echo "git commit: $(git rev-parse HEAD)"; git status -s | head -30
    git diff --stat | tail -1
  } 2>&1 | tee "$OUT/logs/env.txt"
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "WARNING: tracked files are modified. Commit them first or the results cannot be tied to a commit."
    git diff > "$OUT/logs/uncommitted.diff"
  fi
fi

# ---------------------------------------------------------------------------------------------- ncu
find_ncu() {
  command -v ncu 2>/dev/null && return
  ls /usr/local/cuda*/nsight-compute*/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | sort | tail -1
}
if has ncu || has bwd; then
  stamp "ncu: locate or install Nsight Compute"
  NCU="$(find_ncu)"
  if [ -z "$NCU" ]; then
    sudo apt-get update -qq
    # NVIDIA's CUDA repo first (the Ubuntu mirror 404'd last time); --fix-missing retries stale packages
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --fix-missing cuda-nsight-compute-12-8 \
      || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --fix-missing nsight-compute
    NCU="$(find_ncu)"
  fi
  if [ -z "$NCU" ] || [ ! -x "$NCU" ]; then
    echo "Nsight Compute is not installed and could not be installed. Skipping ncu and bwd stages."
    STAGES="${STAGES//ncu/}"; STAGES="${STAGES//bwd/}"
  else
    echo "ncu: $NCU"; "$NCU" --version | tail -1
    # A100 byte counters: dram__bytes_read.sum / dram__bytes_write.sum. Probe rather than assume.
    Q="$("$NCU" --query-metrics 2>/dev/null)"
    if echo "$Q" | grep -qE '^dram__bytes_read '; then MET_READ=dram__bytes_read.sum; MET_WRITE=dram__bytes_write.sum
    else MET_READ=dram__bytes_op_read.sum; MET_WRITE=dram__bytes_op_write.sum; fi
    echo "byte metrics: $MET_READ / $MET_WRITE"
    # profiling counters need root on most cloud images (ERR_NVGPUCTRPERM)
    PREFIX=""
    SMOKE="$("$NCU" --profile-from-start off --metrics "$MET_READ" --csv --page raw python -m scripts.profile_target \
              --method triton_fa2 --n 1024 --heads 8 2>&1)"
    if echo "$SMOKE" | grep -q "ERR_NVGPUCTRPERM"; then
      echo "counters need root; using sudo"
      PREFIX="sudo -E env PATH=$PATH HOME=$HOME"
      SMOKE="$($PREFIX "$NCU" --profile-from-start off --metrics "$MET_READ" --csv --page raw python -m scripts.profile_target \
                --method triton_fa2 --n 1024 --heads 8 2>&1)"
    fi
    if ! echo "$SMOKE" | grep -q "$MET_READ"; then
      echo "ncu smoke test FAILED; first lines of output:"; echo "$SMOKE" | head -15
      echo "Skipping ncu and bwd stages."; STAGES="${STAGES//ncu/}"; STAGES="${STAGES//bwd/}"
    else
      echo "ncu smoke test ok"
    fi
  fi
fi

if has ncu; then
  stamp "ncu: HBM traffic vs N (8 heads, d=128, causal, bf16; traffic scales linearly with heads)"
  NS="1024 2048 4096 8192 16384"; [ "$QUICK" = 1 ] && NS="1024 2048"
  export NCU NCU_PREFIX="$PREFIX" MET_READ MET_WRITE VENV PT_ARGS="--heads 8 --head-dim 128" PROF_DIR="$OUT/ncu/raw"
  METHODS="triton_naive triton_rabe_staats triton_fa1 triton_fa2 flash_attn"
  for n in $NS; do
    specs=(); for m in $METHODS; do specs+=("$m fwd" "$m bwd"); done
    bash scripts/ncu_dram.sh "$n" "${specs[@]}" > "$OUT/ncu/ncu_summary_N$n.txt" 2>&1
    grep -E "^(TOTAL|== .*(no ncu|not collected))" "$OUT/ncu/ncu_summary_N$n.txt"
  done
fi

# ---------------------------------------------------------------------------------------------- decomp
if has decomp; then
  stamp "decomp: PyTorch Rabe-Staats -> Triton Rabe-Staats -> Triton FA2 -> CUDA flash-attn, same shapes"
  M="naive rabe_staats triton_naive triton_rabe_staats triton_fa2 flash_attn sdpa_flash"
  if [ "$QUICK" = 1 ]; then
    python -m bench.sweep --methods $M --n 1024 2048 --mask both --pass-type both --heads 16 --head-dim 128 \
      --repeats 3 --warmup 2 --out-dir "$OUT/decomp/shape128h" 2>&1 | grep -vi warn | tail -5
  else
    # RQ2 shape (matches results_rq2): batch 1, 128 heads
    python -m bench.sweep --methods $M --log2n-min 10 --log2n-max 14 --mask both --pass-type both --heads 128 \
      --head-dim 128 --repeats 10 --warmup 10 --out-dir "$OUT/decomp/shape128h" 2>&1 | grep -vi warn | grep -v "^ok" | tail -8
    # primary-study shape (matches results_primary): batch 1, 8 heads, with the error column filled
    python -m bench.sweep --methods $M --log2n-min 10 --log2n-max 15 --mask both --pass-type both --heads 8 \
      --head-dim 128 --repeats 10 --warmup 10 --check-error --out-dir "$OUT/decomp/shape8h" 2>&1 \
      | grep -vi warn | grep -v "^ok" | tail -8
  fi
fi

# ---------------------------------------------------------------------------------------------- extend
if has extend; then
  stamp "extend: long sequences (batch 1, 8 heads, d=128). Few repeats on purpose: these are capability points, not the main curves."
  if [ "$QUICK" = 1 ]; then
    python -m bench.sweep --methods flash_attn --n 65536 --mask causal --pass-type forward --heads 8 --head-dim 128 \
      --repeats 2 --warmup 1 --out-dir "$OUT/extend" 2>&1 | grep -vi warn | tail -3
  else
    python -m bench.sweep --methods flash_attn sdpa_flash --n 131072 262144 524288 --mask both --pass-type forward \
      --heads 8 --head-dim 128 --repeats 5 --warmup 2 --out-dir "$OUT/extend" 2>&1 | grep -vi warn | grep -v "^ok" | tail -6
    python -m bench.sweep --methods flash_attn sdpa_flash --n 131072 262144 --mask both --pass-type forward_backward \
      --heads 8 --head-dim 128 --repeats 3 --warmup 1 --out-dir "$OUT/extend" 2>&1 | grep -vi warn | grep -v "^ok" | tail -6
    python -m bench.sweep --methods rabe_staats performer linformer --n 131072 262144 --mask both --pass-type forward \
      --heads 8 --head-dim 128 --repeats 3 --warmup 1 --out-dir "$OUT/extend" 2>&1 | grep -vi warn | grep -v "^ok" | tail -8
  fi
fi

# ---------------------------------------------------------------------------------------------- bwd
if has bwd; then
  stamp "bwd: full Nsight Compute profile of the backward kernels (N=8192, causal, 128 heads, d=128)"
  N=8192; [ "$QUICK" = 1 ] && N=2048
  for spec in "triton_fa2 _fa2_bwd_kernel" "triton_fa1 _fa1_bwd_kernel" "flash_attn flash_bwd"; do
    set -- $spec; m=$1; kern=$2
    $PREFIX "$NCU" --profile-from-start off --kernel-name "regex:$kern" --launch-count 1 --set full -f \
      -o "$OUT/bwd/${m}_bwd_N$N" python -m scripts.profile_target --method "$m" --n "$N" --causal --backward \
      --heads 128 --head-dim 128 > "$OUT/bwd/${m}_bwd.log" 2>&1
    echo "== $m ($kern)"
    $PREFIX "$NCU" --import "$OUT/bwd/${m}_bwd_N$N.ncu-rep" --page details 2>/dev/null \
      | grep -E "^\s+(Duration|Compute \(SM\) Throughput|Memory Throughput|DRAM Throughput|Registers Per Thread|Achieved Occupancy|Theoretical Occupancy|Block Size|Grid Size)" \
      | sed 's/  */ /g' | tee -a "$OUT/bwd/summary.txt"
  done
fi

# ---------------------------------------------------------------------------------------------- bundle
stamp "bundle"
tar czf "$OUT.tar.gz" "$OUT" closeout.log 2>/dev/null || tar czf "$OUT.tar.gz" "$OUT"
ls -la "$OUT.tar.gz"
stamp "DONE. Copy $OUT.tar.gz back to your machine."
