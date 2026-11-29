#!/usr/bin/env bash
for c in ncu /usr/local/cuda/bin/ncu /usr/local/cuda-12.8/bin/ncu; do command -v "$c" >/dev/null 2>&1 && { echo "ncu: $(command -v $c)"; "$c" --version | tail -1; break; }; done
ls -d /opt/nvidia/nsight-compute/* 2>/dev/null
echo "sudo without password: $(sudo -n true 2>/dev/null && echo yes || echo no)"
echo "profiling restricted to admin: $(grep -o 'RmProfilingAdminOnly: [0-9]' /proc/driver/nvidia/params 2>/dev/null || echo unknown)"
bash ~/mon.sh 1
