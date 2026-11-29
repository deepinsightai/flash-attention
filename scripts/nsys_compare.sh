#!/usr/bin/env bash
# Nsight Systems kernel summary for one call of each method (run inside WSL/Linux).
# Usage: bash scripts/nsys_compare.sh N "method mode" ...     mode = fwd | bwd (bwd = forward + backward)
# Example: bash scripts/nsys_compare.sh 8192 "triton_rabe_staats fwd" "triton_rabe_staats bwd" "rabe_staats fwd"
# Same setup as nsys_profile.sh (Nsight Systems >= 2025 needed for Blackwell), but takes the pass type and
# profiles the causal case.
N="${1:-8192}"; shift || true
[ $# -eq 0 ] && set -- "triton_rabe_staats fwd" "triton_rabe_staats bwd"
export PATH=/opt/nvidia/nsight-systems/2026.1.3/target-linux-x64:/usr/local/cuda-12.8/bin:$PATH
source ~/fa-venv/bin/activate
mkdir -p /tmp/prof
for spec in "$@"; do
  set -- $spec; m=$1; mode=$2; extra=""; [ "$mode" = bwd ] && extra="--backward"
  nsys profile -f true --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda,nvtx \
    -o "/tmp/prof/${m}_$mode" python -m scripts.profile_target --method "$m" --n "$N" --causal $extra >/dev/null 2>&1
  echo "== $m $mode N=$N causal"
  nsys stats --report cuda_gpu_kern_sum --format csv --force-export=true "/tmp/prof/${m}_$mode.nsys-rep" 2>/dev/null \
    | python3 -c "
import sys, csv
rows = [l for l in sys.stdin if l.strip()]
s = next(i for i, l in enumerate(rows) if l.lstrip('\"').startswith('Time (%)'))
tot = 0
for r in csv.DictReader(rows[s:]):
    t = float(r['Total Time (ns)']) / 1e3; tot += t
    print(f\"{float(r['Time (%)']):6.1f}%  {t:10.1f} us  n={r['Instances']:>4s}  {r['Name'][:80]}\")
print(f'total GPU kernel time {tot/1e3:.2f} ms')
"
done