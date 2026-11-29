#!/usr/bin/env bash
# Wait until the re-tuning (stage 2 of a100_v2.sh) has written its tuning file, then stop a100_v2.sh
# before stage 3 starts GPU work. The new tuning file and all logs are kept.
while ! grep -q "^=== .* 3 correctness" ~/v2.log 2>/dev/null; do sleep 2; done
pkill -f "bash scripts/a100_v2.sh"
sleep 1
for p in $(pgrep -f "scripts.cross_check|pytest|bench.sweep|accuracy_sweep"); do kill "$p" 2>/dev/null; done
echo "$(date +%T) paused a100_v2.sh after tuning (stage 3 not run)" | tee -a ~/v2.log
