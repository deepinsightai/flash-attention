#!/usr/bin/env bash
# Full save of everything produced on the instance (data, plots, logs, tuning, environment pieces).
set -u
cd ~
SP=fa1-venv/lib/python3.12/site-packages
tar -czf ~/save-data.tar.gz session.log continue.log ncu.log bench 2>/dev/null           # code + all results/plots/logs
tar -czf ~/save-fa1-build.tar.gz $SP/flash_attn $SP/flash_attn-1.0.9.dist-info $SP/flash_attn_cuda*.so 2>/dev/null
tar -czf ~/save-triton-cache.tar.gz .triton/cache 2>/dev/null
pip_freeze() { "$1/bin/python" -m pip freeze 2>/dev/null || uv pip freeze --python "$1/bin/python" 2>/dev/null; }
pip_freeze ~/bench-venv > ~/bench-venv.freeze.txt
pip_freeze ~/fa1-venv > ~/fa1-venv.freeze.txt
for f in save-data.tar.gz save-fa1-build.tar.gz save-triton-cache.tar.gz bench-venv.freeze.txt fa1-venv.freeze.txt; do
  echo "$f $(stat -c %s ~/$f) $(sha256sum ~/$f | cut -c1-16)"
done
echo "files in data archive: $(tar -tzf ~/save-data.tar.gz | grep -v '/$' | wc -l)"
