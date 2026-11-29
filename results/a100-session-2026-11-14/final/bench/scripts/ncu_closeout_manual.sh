#!/usr/bin/env bash
# AI-assisted: runs the ncu and bwd stages of scripts/a100_closeout.sh by hand, without editing it,
# because its metric probe picked the Blackwell names (dram__bytes_op_*) on the A100. Same loops, sizes and
# methods as the closeout; A100 metric names passed through ncu_dram.sh's MET_READ/MET_WRITE overrides.
# The bwd profile uses the regex _fa2_bwd so both halves of the rewritten FA2 backward (dK/dV and dQ) are captured.
# Then runs scripts/ncu_rq2.sh (128 heads, both masks, base units, official FA1) into results_ncu.
#     nohup setsid bash scripts/ncu_closeout_manual.sh > ~/ncu_manual.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=closeout; mkdir -p "$OUT"/{ncu,bwd,logs}
stamp() { echo "=== $(date +%T) $*"; }
export NCU=/usr/bin/ncu NCU_PREFIX="sudo -E env PATH=$HOME/bench-venv/bin:$PATH HOME=$HOME" VENV="$HOME/bench-venv"
export MET_READ=dram__bytes_read.sum MET_WRITE=dram__bytes_write.sum PT_ARGS="--heads 8 --head-dim 128" PROF_DIR="$OUT/ncu/raw"
source "$VENV/bin/activate"

stamp "smoke test with the A100 metric names"
$NCU_PREFIX "$NCU" --profile-from-start off --metrics "$MET_READ,$MET_WRITE" --csv --page raw \
  python -m scripts.profile_target --method triton_fa2 --n 1024 --heads 8 > "$OUT/logs/smoke.txt" 2>&1
tail -1 "$OUT/logs/smoke.txt" | cut -c1-160
grep -q "$MET_READ" "$OUT/logs/smoke.txt" && echo "ncu smoke test ok" || { echo "smoke test FAILED"; exit 1; }

stamp "ncu: HBM traffic vs N (closeout stage: 8 heads, d=128, causal, bf16)"
METHODS="triton_naive triton_rabe_staats triton_fa1 triton_fa2 flash_attn"
for n in 1024 2048 4096 8192 16384; do
  specs=(); for m in $METHODS; do specs+=("$m fwd" "$m bwd"); done
  bash scripts/ncu_dram.sh "$n" "${specs[@]}" > "$OUT/ncu/ncu_summary_N$n.txt" 2>&1
  grep -E "^(TOTAL|== .*(no ncu|not collected))" "$OUT/ncu/ncu_summary_N$n.txt"
done
echo "--- units row of one raw export (ncu_dram.sh assumes bytes)"
f=$(ls "$OUT"/ncu/raw/*.raw | head -1); grep -m1 '^"","' "$f" | tr ',' '\n' | grep -n . | tail -4

stamp "bwd: full profile of the backward kernels (closeout stage; regex widened to both FA2 kernels)"
N=8192
for spec in "triton_fa2 _fa2_bwd" "triton_fa1 _fa1_bwd_kernel" "flash_attn flash_bwd"; do
  set -- $spec; m=$1; kern=$2
  cnt=1; [ "$m" = triton_fa2 ] && cnt=2
  $NCU_PREFIX "$NCU" --profile-from-start off --kernel-name "regex:$kern" --launch-count "$cnt" --set full -f \
    -o "$OUT/bwd/${m}_bwd_N$N" python -m scripts.profile_target --method "$m" --n "$N" --causal --backward \
    --heads 128 --head-dim 128 > "$OUT/bwd/${m}_bwd.log" 2>&1
  echo "== $m ($kern)" | tee -a "$OUT/bwd/summary.txt"
  $NCU_PREFIX "$NCU" --import "$OUT/bwd/${m}_bwd_N$N.ncu-rep" --page details 2>/dev/null \
    | grep -E "^\s+(Duration|Compute \(SM\) Throughput|Memory Throughput|DRAM Throughput|Registers Per Thread|Achieved Occupancy|Theoretical Occupancy|Block Size|Grid Size)|^  [_a-z].*\(" \
    | sed 's/  */ /g' | tee -a "$OUT/bwd/summary.txt"
done

stamp "corrected RQ2 profiling (ncu_rq2.sh: 128 heads, both masks, base units, official FA1)"
bash scripts/ncu_rq2.sh 2>&1 | tail -60

stamp "bundle"
tar czf closeout.tar.gz closeout results_ncu 2>/dev/null; ls -la closeout.tar.gz
stamp "NSIGHT DONE"
