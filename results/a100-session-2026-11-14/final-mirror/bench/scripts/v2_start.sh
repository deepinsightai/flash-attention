#!/usr/bin/env bash
cd ~/bench
echo "running before start: $(ps -eo pid,cmd | grep -E 'bash scripts/a100_v2.sh|scripts.tune_triton' | grep -v grep | wc -l)"
sed -i 's/\r$//' scripts/a100_v2.sh
[ -f session/v2_2_tuning.log ] && mv session/v2_2_tuning.log session/v2_2_tuning_BUGGY_earlystop.log
[ -f ~/v2.log ] && mv ~/v2.log ~/v2_attempt1_stopped.log
echo "fixed tuner: $(grep -c best_points scripts/tune_triton.py) refs; tune line: $(grep -o 'scripts.tune_triton[^|]*' scripts/a100_v2.sh)"
cmp -s configs/tuning/nvidia-a100-sxm4-40gb-40gb.json configs/tuning/nvidia-a100-sxm4-40gb-40gb.v1.json && echo "v1 tuning kept"
nohup setsid bash scripts/a100_v2.sh > ~/v2.log 2>&1 < /dev/null &
sleep 3
head -3 ~/v2.log
