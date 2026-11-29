#!/usr/bin/env bash
cd ~/bench 2>/dev/null && echo "repo root candidate: $(pwd)"; ls -d bench scripts tests 2>/dev/null | tr '\n' ' '; echo
echo "--- a100_closeout.sh present?"; ls -la scripts/a100_closeout.sh 2>&1
echo "--- other copies on the instance"; find ~ -name 'a100_closeout.sh' 2>/dev/null
echo "--- nvidia-smi"; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
ps -eo pid,etime,cmd | grep -E 'a100_v2|tune_triton|bench.sweep' | grep -vE 'grep|closeout_check'
echo "--- venv"; ls -d ~/bench-venv 2>&1
echo "--- git status"; git status 2>&1 | head -3
