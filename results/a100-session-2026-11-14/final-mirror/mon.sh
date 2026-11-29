#!/usr/bin/env bash
# usage: bash ~/mon.sh <samples> <interval-seconds>
n="${1:-1}"; dt="${2:-30}"
for i in $(seq 1 "$n"); do
  stage=$(grep -E "^=== " ~/continue.log | tail -1 | cut -c5-80)
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)
  tuned=$(grep -c "best" ~/bench/session/3_tuning.log 2>/dev/null)
  ok=$(cat ~/bench/session/5*.log ~/bench/session/P_primary.log 2>/dev/null | grep -c "^ok")
  echo "$(date +%T) | ${stage} | gpu ${gpu} | compiled $(ls ~/.triton/cache | wc -l) | tuned groups ${tuned} | sweep configs done ${ok}"
  [ "$i" -lt "$n" ] && sleep "$dt"
done
