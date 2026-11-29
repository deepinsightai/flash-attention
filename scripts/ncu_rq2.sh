#!/usr/bin/env bash
# AI-assisted: Nsight Compute stage for RQ2 - measured HBM traffic per method.
# Waits for scripts/a100_continue.sh to finish (so profiling never overlaps timed runs), installs
# Nsight Compute if needed, profiles one call per configuration, keeps every raw report, and
# writes results_ncu/ncu_summary.csv plus plots.
#     nohup setsid bash scripts/ncu_rq2.sh > ~/ncu.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results_ncu; mkdir -p "$OUT/reports" "$OUT/csv" session
stamp() { echo "=== $(date +%T) $*"; }

stamp "waiting for the timed sweeps to finish"
while pgrep -f a100_continue.sh >/dev/null; do sleep 20; done
stamp "timed sweeps finished"

NCU=$(command -v ncu || ls /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | tail -1)
if [ -z "$NCU" ]; then
  stamp "installing Nsight Compute"
  bash scripts/ncu_install.sh   # cached .deb first, apt with timeouts last (the plain apt-get update hung once)
  NCU=$(command -v ncu || ls /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | tail -1)
fi
[ -x "$NCU" ] || { echo "Nsight Compute not available; stopping"; exit 1; }
echo "ncu: $NCU ($("$NCU" --version | tail -1))"

METRICS=dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed
run() {  # venv method n mask pass
  local venv=$1 m=$2 n=$3 mask=$4 pas=$5 tag="$2_N$3_$4_$5" flags=""
  [ "$mask" = causal ] && flags="$flags --causal"
  [ "$pas" = fwd_bwd ] && flags="$flags --backward"
  sudo -E env HOME="$HOME" PATH="$PATH" "$NCU" --profile-from-start off --metrics "$METRICS" \
    -f -o "$OUT/reports/$tag" "$venv/bin/python" -m scripts.profile_target --method "$m" --n "$n" \
    --heads 128 --head-dim 128 $flags > "$OUT/reports/$tag.log" 2>&1
  if [ -f "$OUT/reports/$tag.ncu-rep" ]; then
    "$NCU" --import "$OUT/reports/$tag.ncu-rep" --csv --page raw --print-units base > "$OUT/csv/$tag.csv" 2>/dev/null
    echo "ok   $tag"
  else
    echo "FAIL $tag: $(grep -m1 -iE 'error|OutOfMemory|Traceback' "$OUT/reports/$tag.log" | cut -c1-120)"
  fi
}

stamp "profiling"
for n in 2048 8192; do
  for mask in noncausal causal; do
    for pas in fwd fwd_bwd; do
      for m in triton_naive triton_rabe_staats triton_fa1 triton_fa2 flash_attn $([ "${HOPPER:-0}" = 1 ] && echo flash_attn_v3); do
        run "$HOME/bench-venv" "$m" "$n" "$mask" "$pas"
      done
      [ "${SKIP_FA1:-0}" = 1 ] || run "$HOME/fa1-venv" flash_attn_v1 "$n" "$mask" "$pas"  # official FA1 builds for Ampere only
    done
  done
done | tee session/N_ncu.log

stamp "summary"
"$HOME/bench-venv/bin/python" -m scripts.ncu_summary "$OUT" | tee -a session/N_ncu.log
stamp "NCU DONE"
