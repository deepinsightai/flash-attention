#!/usr/bin/env bash
# AI-assisted
# Build official FlashAttention-3 (Hopper) into the venv made by scripts/lambda_setup.sh.
# Run on an H100/H200/GH200 machine after lambda_setup.sh. FA3 has no prebuilt wheel, so this
# compiles the `hopper/` extension from source (slow: expect 20 to 60+ minutes, RAM heavy).
#
#   bash scripts/hopper_fa3_setup.sh
#
# Installs the top-level module `flash_attn_interface`. It does not touch the FA2 `flash_attn`.
set -euo pipefail

VENV="${VENV:-$HOME/bench-venv}"
FA_REF="${FA_REF:-v2.8.3}"            # git tag/branch of Dao-AILab/flash-attention to build hopper/ from
SRC="${SRC:-$HOME/flash-attention-src}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
if [ "$CC" != "90" ]; then
  echo "FA3 needs compute capability 9.0 (Hopper); this GPU is $CC. Aborting." >&2
  exit 1
fi

command -v nvcc >/dev/null 2>&1 || { echo "nvcc not found: FA3 needs the CUDA toolkit (12.3+). Install it or use a CUDA devel image." >&2; exit 1; }
echo "nvcc: $(nvcc --version | tail -1)"

if python -c "import flash_attn_interface" 2>/dev/null; then
  echo "flash_attn_interface already installed"; exit 0
fi

[ -d "$SRC/.git" ] || git clone https://github.com/Dao-AILab/flash-attention.git "$SRC"
git -C "$SRC" fetch --tags -q
git -C "$SRC" checkout -q "$FA_REF"
echo "building hopper/ at $(git -C "$SRC" rev-parse --short HEAD) ($FA_REF)"

MEM_GB=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
JOBS=$(( MEM_GB / 8 )); [ "$JOBS" -lt 1 ] && JOBS=1
[ "$JOBS" -gt "$(nproc)" ] && JOBS=$(nproc)
echo "MAX_JOBS=$JOBS (RAM available ${MEM_GB} GB)"

cd "$SRC/hopper"
# Build only what the study uses (bf16, head dims 64 and 128, no FP8/split/paged variants) to cut compile time.
# These switches exist in hopper/setup.py; if the pinned ref lacks one, the build ignores it.
export FLASH_ATTENTION_DISABLE_FP8=TRUE FLASH_ATTENTION_DISABLE_FP16=TRUE \
       FLASH_ATTENTION_DISABLE_SPLIT=TRUE FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE \
       FLASH_ATTENTION_DISABLE_APPENDKV=TRUE FLASH_ATTENTION_DISABLE_LOCAL=TRUE \
       FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE FLASH_ATTENTION_DISABLE_PACKGQA=TRUE \
       FLASH_ATTENTION_DISABLE_HDIM96=TRUE \
       FLASH_ATTENTION_DISABLE_HDIM192=TRUE FLASH_ATTENTION_DISABLE_HDIM256=TRUE
MAX_JOBS="$JOBS" NVCC_THREADS=2 python -m pip install --no-build-isolation --no-cache-dir .

python - <<'PY'
import torch, flash_attn_interface as f
q = torch.randn(1, 1024, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
out = f.flash_attn_func(q, q.detach().clone(), q.detach().clone(), causal=True)
out = out[0] if isinstance(out, tuple) else out
out.sum().backward()
print("FA3 forward+backward OK", tuple(out.shape))
PY
