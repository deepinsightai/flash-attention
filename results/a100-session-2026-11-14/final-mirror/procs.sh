#!/usr/bin/env bash
ps -eo pid,ppid,etime,cmd | grep -E 'a100_v2|tune_triton|bench.sweep|ncu_rq2' | grep -vE 'grep|procs.sh'
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
