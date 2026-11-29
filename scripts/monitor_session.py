"""Read-only check-in on a running Lambda instance, once a minute.

# AI-assisted: whole script.

Each minute it records one line to a local log (default monitor_<instance>.log) with: instance status and cost so
far (Lambda API), then over SSH: GPU utilisation, memory and temperature, whether the session process is alive,
the current/last stage, the newest log line, disk free, and the FA3 build state on Hopper. It prints an ALERT line
when something needs a human: session process died, a stage failed or finished, GPU idle for 3 checks while the
session should be running, SSH unreachable for 3 checks, instance status not 'active', or the time budget reached.

It only reads. It never stops, terminates or changes anything on the instance (stopping stays a human decision).

    python -m scripts.monitor_session                       # the single running instance
    python -m scripts.monitor_session --interval 60 --budget-min 240 --session-dir session_a100
"""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import time
from pathlib import Path

from scripts.lambda_cloud import SSH_KEY, Client

REMOTE_CMD = r"""
echo "GPU $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)"
echo "PROC $(pgrep -fc '[s]cripts[.]session ' || true)"
echo "DISK $(df -h ~ | awk 'NR==2{print $4" free"}')"
D=$(ls -d ~/session_*/ 2>/dev/null | head -1)
echo "DIR $D"
[ -n "$D" ] && echo "DONE $(ls $D/done 2>/dev/null | tr '\n' ' ')"
[ -n "$D" ] && echo "STAGE $(ls -t $D/logs/*.log 2>/dev/null | head -1 | xargs -r basename)"
[ -n "$D" ] && echo "LAST $(ls -t $D/logs/*.log 2>/dev/null | head -1 | xargs -r tail -n 1 | cut -c1-120)"
echo "SESSLOG $(ls -t ~/session_*.log 2>/dev/null | head -1 | xargs -r tail -n 2 | tr '\n' '|' | cut -c1-200)"
pgrep -f "[h]opper_fa3_setup" >/dev/null && echo "FA3B $(tail -n 1 ~/bench/session_logs/fa3_build.log 2>/dev/null | cut -c1-100)"
exit 0
"""


def ssh(ip: str, cmd: str, timeout: int = 25) -> tuple[int, str]:
    try:
        r = subprocess.run(["ssh", "-i", str(SSH_KEY), "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                            "-o", "ConnectTimeout=10", f"ubuntu@{ip}", "bash -s"], input=cmd.replace("\r", "").encode(), capture_output=True, timeout=timeout)  # script on stdin as bytes: no quoting problems and no CRLF translation
        return r.returncode, r.stdout.decode(errors="replace").strip()
    except subprocess.TimeoutExpired:
        return 124, ""


def parse(out: str) -> dict:
    d = {}
    for line in out.splitlines():
        k, _, v = line.partition(" ")
        d[k.rstrip(":")] = v.strip()
    return d


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instance", help="instance id (default: the only running instance)")
    p.add_argument("--interval", type=int, default=60, help="seconds between check-ins")
    p.add_argument("--budget-min", type=float, default=None, help="alert when the instance has been up this long")
    p.add_argument("--log", default=None)
    p.add_argument("--already-up-min", type=float, default=0, help="minutes the instance was up before this monitor started")
    p.add_argument("--once", action="store_true")
    a = p.parse_args(argv)

    c = Client()
    t_first = time.time()
    prev_done: set[str] = set()
    idle = unreachable = 0
    seen_proc = False
    while True:
        now = dt.datetime.now().strftime("%H:%M:%S")
        inst = [i for i in c.instances() if not a.instance or i["id"] == a.instance]
        if not inst:
            print(f"{now} no matching instance (nothing is billing)")
            return 0
        i = inst[0]
        rate = i["instance_type"]["price_cents_per_hour"] / 100
        if i.get("created"):
            up_h = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(i["created"].replace("Z", "+00:00"))).total_seconds() / 3600
        else:  # the API does not always return a creation time: count from the first check-in plus --already-up-min
            up_h = (time.time() - t_first) / 3600 + a.already_up_min / 60
        alerts = []
        line = f"{now} {i['id'][:8]} {i['status']} up {up_h * 60:.0f}m ${up_h * rate:.2f}"
        if i["status"] != "active":
            alerts.append(f"instance status is {i['status']}")
        if i.get("ip") and i["status"] == "active":
            rc, out = ssh(i["ip"], REMOTE_CMD)
            if rc in (124, 255) or not out:  # 255 = ssh itself failed; other codes are just the last remote command
                unreachable += 1
                line += f" | ssh unreachable x{unreachable}"
                if unreachable >= 3:
                    alerts.append("ssh unreachable for 3 checks")
            else:
                unreachable = 0
                f = parse(out)
                util, mem_used, mem_tot, temp = (f.get("GPU", ",,,").replace(" ", "").split(",") + [""] * 4)[:4]
                proc = int(f.get("PROC", "0") or 0)
                done = set(f.get("DONE", "").split())
                line += f" | gpu {util}% {mem_used}/{mem_tot}MiB {temp}C | session proc {proc} | done: {','.join(sorted(done)) or '-'}"
                line += f" | {f.get('STAGE', '')}: {f.get('LAST', '')}"
                if f.get("FA3B"):
                    line += f" | FA3 build: {f['FA3B']}"
                seen_proc |= proc > 0
                if seen_proc and proc == 0:
                    alerts.append("session process is no longer running")
                for s in sorted(done - prev_done):
                    if prev_done or s:
                        alerts.append(f"stage finished: {s}")
                prev_done = done
                idle = idle + 1 if (proc > 0 and util.isdigit() and int(util) < 5) else 0
                if idle >= 3:
                    alerts.append("GPU idle for 3 checks while the session runs (CPU-bound stage or hang?)")
                if "failed" in f.get("SESSLOG", "") or "SKIPPED" in f.get("SESSLOG", ""):
                    alerts.append(f"session log: {f['SESSLOG'][:120]}")
        if a.budget_min and up_h * 60 >= a.budget_min:
            alerts.append(f"time budget of {a.budget_min:.0f} min reached; the instance is still billing")
        log = Path(a.log or f"monitor_{i['id'][:8]}.log")
        with log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n" + "".join(f"  ALERT {x}\n" for x in alerts))
        print(line, flush=True)
        for x in alerts:
            print(f"  ALERT {x}", flush=True)
        if a.once:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    raise SystemExit(main())
