#!/usr/bin/env bash
# Nsight Compute DRAM traffic per kernel for one call of each method (run inside WSL/Linux).
# Usage: bash scripts/ncu_dram.sh N "method mode" ...      mode = fwd | bwd (bwd = forward + backward)
# Example: bash scripts/ncu_dram.sh 4096 "triton_naive fwd" "triton_rabe_staats fwd" "triton_fa2 fwd"
# Prints, per method, the HBM bytes read and written summed over all kernels of the call, plus the
# per-kernel-name breakdown. Profiles the causal case.
#
# Environment overrides (defaults suit the WSL/RTX 5080 box):
#   NCU         path to ncu                      (default: newest under /opt/nvidia/nsight-compute)
#   VENV        virtualenv to activate           (default: ~/fa-venv)
#   NCU_PREFIX  command prefix, e.g. "sudo -E env PATH=$PATH HOME=$HOME" when counters need root
#   MET_READ / MET_WRITE   DRAM byte metric names (default: dram__bytes_op_read.sum / ..._write.sum, the
#                          names on Blackwell; Ampere uses dram__bytes_read.sum / dram__bytes_write.sum)
#   PT_ARGS     extra profile_target args        (default: none; e.g. "--heads 8 --head-dim 128")
#   PROF_DIR    where raw csv go                 (default: /tmp/prof)
N="${1:-4096}"; shift || true
NCU="${NCU:-$(ls -d /opt/nvidia/nsight-compute/*/ 2>/dev/null | sort | tail -1)ncu}"
MET_READ="${MET_READ:-dram__bytes_op_read.sum}"; MET_WRITE="${MET_WRITE:-dram__bytes_op_write.sum}"
PROF_DIR="${PROF_DIR:-/tmp/prof}"
source "${VENV:-$HOME/fa-venv}/bin/activate"
mkdir -p "$PROF_DIR"
for spec in "$@"; do
  set -- $spec; m=$1; mode=$2; extra=""; [ "$mode" = bwd ] && extra="--backward"
  out="$PROF_DIR/ncu_${m}_${mode}_$N.csv"
  $NCU_PREFIX "$NCU" --profile-from-start off --metrics "$MET_READ,$MET_WRITE,gpu__time_duration.sum" \
    --csv --page raw python -m scripts.profile_target --method "$m" --n "$N" --causal $extra --warmup 2 $PT_ARGS \
    > "$out.raw" 2>"$out.err"
  python3 - "$m" "$mode" "$N" "$out.raw" "$MET_READ" "$MET_WRITE" <<'EOF'
import sys, csv, collections
m, mode, n, path, kr, kw = sys.argv[1:]
lines = [l for l in open(path) if l.startswith('"ID"') or (l[:1] == '"' and l[1:2].isdigit())]
if not lines:
    print(f"== {m} {mode} N={n}: no ncu data (see {path[:-4]}.err)"); sys.exit()
rows = list(csv.DictReader(lines))
if kr not in rows[0]:
    print(f"== {m} {mode} N={n}: metric {kr} was not collected; set MET_READ/MET_WRITE for this GPU"); sys.exit()
def val(r, k):
    return float(r[k].replace(",", "")) if r.get(k) else 0.0
agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
tot = [0.0, 0.0, 0.0]
for r in rows:
    if r.get("ID") == "": continue
    name = r["Kernel Name"].split("(")[0][:48]
    rb, wb, t = val(r, kr), val(r, kw), val(r, "gpu__time_duration.sum")
    agg[name][0] += 1; agg[name][1] += rb; agg[name][2] += wb; agg[name][3] += t
    tot[0] += rb; tot[1] += wb; tot[2] += t
print(f"== {m} {mode} N={n} causal   bytes, ns")
print(f"TOTAL {m} {mode} N={n}  read_MB {tot[0]/1e6:.1f}  write_MB {tot[1]/1e6:.1f}  gpu_time_us {tot[2]/1e3:.1f}")
for name, (c, rb, wb, t) in sorted(agg.items(), key=lambda kv: -(kv[1][1] + kv[1][2])):
    print(f"  n={c:3d}  read {rb:12.1f}  write {wb:12.1f}  time {t:12.1f}  {name}")
EOF
done