#!/usr/bin/env bash
cd ~/bench
if ps -eo cmd | grep -E '^python -u -m bench.sweep' >/dev/null; then echo "a sweep is still running; not starting"; exit 1; fi
echo "gpu processes before start: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
nohup setsid bash -c 'source ~/bench-venv/bin/activate; python -u -m bench.sweep --methods performer --batch 1 --heads 8 --head-dim 128 --log2n-min 9 --log2n-max 16 --mask causal --pass-type forward_backward --repeats 10 --warmup 3 --dtype bf16 --check-error --error-max-n 4096 --out-dir results_primary_performer_split > ~/performer_split.log 2>&1' > /dev/null 2>&1 < /dev/null &
sleep 2; echo started
