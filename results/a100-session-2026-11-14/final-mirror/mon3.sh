#!/usr/bin/env bash
L=~/bench/session/N_ncu.log
echo "$(date +%T) ok=$(grep -c '^ok' $L) fail=$(grep -c '^FAIL' $L) last=[$(tail -1 $L | cut -c1-60)] $(grep -E 'NSIGHT DONE' ~/ncu_manual.log)"
