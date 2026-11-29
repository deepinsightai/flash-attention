#!/usr/bin/env bash
cd ~/bench; source ~/bench-venv/bin/activate
sudo -E env PATH=$HOME/bench-venv/bin:$PATH HOME=$HOME /usr/bin/ncu --profile-from-start off \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum --csv --page raw \
  python -m scripts.profile_target --method triton_fa2 --n 1024 --heads 8 2>&1 > /tmp/smoke_full.txt
python3 - <<'EOF'
import csv
lines = [l for l in open('/tmp/smoke_full.txt') if l.startswith('"')]
rows = list(csv.reader(lines))
hdr, units, first = rows[0], rows[1], rows[2]
for col in ("dram__bytes_read.sum", "dram__bytes_write.sum"):
    if col in hdr:
        i = hdr.index(col); print(f"{col}: present, unit '{units[i]}', value {first[i]}")
    else:
        print(f"{col}: MISSING")
EOF
