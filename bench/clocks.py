"""GPU state at the end of each timed configuration: SM clock, temperature, power, throttle reasons.

# AI-assisted: whole module.

Why: the A100 session drifted 7 to 28% between early and late runs and the H100 throttled (SM clock 1080 to
1755 MHz) with nothing in the data to show it. One `nvidia-smi` query per configuration (about 50 ms, outside the
timed region) records the state in which each row was measured. The throttle-reason bits are NVML's
clocksThrottleReasons: 0x1 idle, 0x4 SW power cap, 0x8 HW slowdown, 0x20 SW thermal, 0x40 HW thermal, 0x80 power brake.
"""

from __future__ import annotations

import subprocess

COLUMNS = ["sm_clock_mhz", "gpu_temp_c", "power_w", "throttle_reasons"]
_QUERY = "clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active"


def gpu_state(device_index: int = 0) -> dict:
    """Current GPU state; empty strings when nvidia-smi is unavailable (so rows still write)."""
    try:
        out = subprocess.run(["nvidia-smi", f"--id={device_index}", f"--query-gpu={_QUERY}",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        sm, temp, power, thr = [x.strip() for x in out.strip().split(",")]
        return {"sm_clock_mhz": sm, "gpu_temp_c": temp, "power_w": power, "throttle_reasons": thr}
    except Exception:  # noqa: BLE001 - monitoring must never break a measurement
        return {c: "" for c in COLUMNS}
