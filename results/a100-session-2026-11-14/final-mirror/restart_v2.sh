#!/usr/bin/env bash
cd ~/bench
kill 46413 46424 44752 2>/dev/null; sleep 3; kill -9 46413 46424 44752 2>/dev/null; sleep 2
echo "left: $(ps -eo cmd | grep -E 'a100_v2|tune_triton' | grep -vE 'grep|restart_v2' | wc -l)"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l | xargs echo "gpu processes:"
cmp -s configs/tuning/nvidia-a100-sxm4-40gb-40gb.json configs/tuning/nvidia-a100-sxm4-40gb-40gb.v1.json && echo "tuning file unchanged (v1)"
mv ~/v2.log ~/v2_attempt2_contended.log
mv session/v2_2_tuning.log session/v2_2_tuning_attempt2_contended.log 2>/dev/null
nohup setsid bash scripts/a100_v2.sh > ~/v2.log 2>&1 < /dev/null &
sleep 3; head -2 ~/v2.log
