#!/usr/bin/env bash
dpkg -l | grep -i nsight | awk '{print $2, $3}'
ls -d /opt/nvidia/nsight-compute* /usr/local/NVIDIA-Nsight-Compute* /usr/lib/nsight-compute* 2>/dev/null
find / -xdev -type f \( -name ncu -o -name nv-nsight-cu-cli \) 2>/dev/null | head
head -8 ~/ncu.log
