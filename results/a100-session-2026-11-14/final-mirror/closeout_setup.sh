#!/usr/bin/env bash
cd ~/bench
sed -i 's/\r$//' scripts/a100_closeout.sh scripts/ncu_dram.sh
echo "repo root: $(pwd) ($(ls -d bench scripts tests | tr '\n' ' '))"
sha256sum scripts/a100_closeout.sh scripts/ncu_dram.sh | cut -c1-16,65-
echo "--- nvidia-smi"; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader
echo "GPU compute processes: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
echo "--- venv: $(ls -d ~/bench-venv)"
echo "--- git status"; git status 2>&1 | head -2
echo "code version file: $(cat COMMIT)"
