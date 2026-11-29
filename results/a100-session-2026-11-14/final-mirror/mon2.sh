#!/usr/bin/env bash
# usage: bash ~/mon2.sh <samples> <interval>
n="${1:-1}"; dt="${2:-30}"
for i in $(seq 1 "$n"); do
  stage=$(grep -E "^=== " ~/v2.log | tail -1 | cut -c5-75)
  last=$(grep -vE "^=== " ~/v2.log | tail -1 | cut -c1-95)
  gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)
  echo "$(date +%T) | ${stage} | gpu ${gpu} | last: ${last}"
  [ "$i" -lt "$n" ] && sleep "$dt"
done
