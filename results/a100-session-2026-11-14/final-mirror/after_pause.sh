#!/usr/bin/env bash
cd ~/bench
echo "--- processes / GPU"
ps -eo pid,cmd | grep -E 'a100_v2|tune_triton|bench.sweep|pytest|cross_check|pause_after' | grep -vE 'grep|after_pause' || true
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
echo "--- stage timeline"; grep -E "^=== |paused" ~/v2.log
echo "--- tuning (v2)"; cat session/v2_2_tuning.log
echo "--- stage 3 correctness"; cat session/v2_3_tests.log 2>/dev/null | grep -vE "^(performer|linformer)"
echo "--- stage 4a partial"; cat session/v2_4a.log 2>/dev/null
ls -la results_rq2_v2/*/ 2>/dev/null
echo "--- tuning files"; ls -la configs/tuning/
