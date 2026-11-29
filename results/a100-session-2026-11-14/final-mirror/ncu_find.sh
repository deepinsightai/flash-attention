#!/usr/bin/env bash
find / -xdev -type f -name ncu 2>/dev/null | head -5
ls /usr/local/cuda/bin 2>/dev/null | head -30 | tr '\n' ' '; echo
readlink -f /usr/local/cuda
apt-cache policy nsight-compute-2025.1.1 nsight-compute 2>/dev/null | grep -E "^[a-z]|Candidate" | head -6
apt-cache search --names-only '^nsight-compute' 2>/dev/null | sort | tail -3
lsb_release -ds
