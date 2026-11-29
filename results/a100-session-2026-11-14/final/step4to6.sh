#!/usr/bin/env bash
cd ~/bench
echo "=== step 4: STAGES=\"ncu bwd\" bash scripts/a100_closeout.sh (unedited)"
cp -n closeout.tar.gz closeout_manual_run.tar.gz
STAGES="ncu bwd" bash scripts/a100_closeout.sh > ~/closeout_stages_ncu_bwd.log 2>&1
grep -E "byte metrics|smoke|Skipping|^=== " ~/closeout_stages_ncu_bwd.log | cut -c1-150

echo "=== step 5: environment capture"
nvidia-smi -q > ~/nvidia-smi-q.txt
uv pip freeze --python ~/bench-venv/bin/python > ~/freeze.txt 2>/dev/null || ~/bench-venv/bin/python -m pip freeze > ~/freeze.txt
uv pip freeze --python ~/fa1-venv/bin/python > ~/freeze-fa1-venv.txt 2>/dev/null
(git -C ~/bench diff 2>&1 || true) > ~/worktree.diff
echo "~/bench is not a git checkout (uploaded package); code version: $(cat ~/bench/COMMIT). The diff of the local worktree is produced on the PC." >> ~/worktree.diff
sha256sum bench/triton_attn/*.py "attention-baselines (1)/attention-baselines/attention_baselines/"*.py bench/*.py scripts/*.py scripts/*.sh > ~/code-hashes.txt
wc -l ~/nvidia-smi-q.txt ~/freeze.txt ~/freeze-fa1-venv.txt ~/code-hashes.txt | tail -5
grep -m1 flash_bwd ~/code-hashes.txt | cut -c1-12

echo "=== step 6: bundle"
cd ~
tar czf final.tar.gz --exclude=.triton --exclude='*venv*' --exclude=__pycache__ -C ~ bench *.log \
  nvidia-smi-q.txt freeze.txt freeze-fa1-venv.txt worktree.diff code-hashes.txt
echo "final.tar.gz $(stat -c %s ~/final.tar.gz) $(sha256sum ~/final.tar.gz | cut -c1-16) files=$(tar -tzf ~/final.tar.gz | grep -v '/$' | wc -l)"
