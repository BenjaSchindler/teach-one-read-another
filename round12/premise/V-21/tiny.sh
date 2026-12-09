#!/bin/sh
# The code test on the CPU: a random 4-layer model through the real scripts. No number of it is a result.
set -e
cd "$(dirname "$0")"
P=python
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
$P check21.py
for g in dev W FV FJ C; do $P run21.py --group $g --limit 24 | tail -2; done
$P analyse21.py --selftest | tail -1
$P analyse21.py
echo "tiny exit 0"
