#!/usr/bin/env bash
# Every non-environment file on the instance, as "size<TAB>path" relative to ~ (venvs, caches, uploads excluded)
cd ~
find . -type f \
  -not -path './bench-venv/*' -not -path './fa1-venv/*' -not -path './.triton/*' -not -path './.cache/*' \
  -not -path './.local/*' -not -path './.ssh/*' -not -path './fa1_src/*' -not -path './snap*' \
  -not -name '*.tar.gz' -not -path './.nv/*' -not -path './.config/*' -not -name '.bash*' -not -name '.profile' \
  -not -name '.sudo_as_admin_successful' -not -name '.viminfo' -not -name '.lesshst' -not -path './.python_history' \
  -not -path '*/__pycache__/*' -not -path './.wget-hsts' \
  -printf '%s\t%P\n' | sort -k2 > ~/inventory.txt
wc -l < ~/inventory.txt
ls -la ~/*.tar.gz ~/bench/*.tar.gz 2>/dev/null | awk '{print $5, $9}'
