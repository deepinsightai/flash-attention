#!/usr/bin/env bash
# AI-assisted
# Install Nsight Compute without hanging. On the A100 box `apt-get update` hung for 9+ minutes on the Ubuntu mirror, while the
# packages were already in /var/cache/apt/archives. Order: already installed -> cached .deb via dpkg -> apt with short timeouts.
command -v ncu >/dev/null 2>&1 && { echo "ncu present: $(ncu --version | tail -1)"; exit 0; }
shopt -s nullglob
debs=(/var/cache/apt/archives/nsight-compute-target_*.deb /var/cache/apt/archives/nsight-compute_*.deb)
if [ ${#debs[@]} -ge 2 ]; then sudo dpkg -i "${debs[@]}" || true; fi
command -v ncu >/dev/null 2>&1 && { echo "installed from cache: $(ncu --version | tail -1)"; exit 0; }
APT="-o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20 -o Acquire::Retries=1"
timeout 240 sudo apt-get $APT update -qq || echo "apt update timed out (continuing)"
timeout 600 sudo DEBIAN_FRONTEND=noninteractive apt-get $APT install -y -qq nsight-compute || true
command -v ncu >/dev/null 2>&1 && { echo "installed via apt: $(ncu --version | tail -1)"; exit 0; }
echo "Nsight Compute could not be installed" >&2; exit 1
