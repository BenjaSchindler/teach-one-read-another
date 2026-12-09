#!/bin/sh
# P-7, CPU code test: a random four-layer model of the 2B's layer types; worlds 96 (fits of a few steps), the readings,
# the analysis. Nothing of it is a result. Every run writes to results/tiny_<RUN>_q2/ (nothing is deleted).   sh tiny.sh RUN [noan]
export V17_TINY=$1 V17_MODEL=q2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
test -n "$1"
test ! -e "results/tiny_$1_q2"
$PY known.py --seed 98 --limit 240 --first 100
for A in "M 0" "M 1" "R 0" "A 0" "A 1"; do set -- $A; $PY fit7.py --arm $1 --seed $2 --world 96 --steps 10 --every 5 --mix known_98.json; done
$PY read7.py --world 96
if [ "$TINY_NOAN" = "1" ]; then echo "tiny exit 0 (no analysis)"; exit 0; fi
$PY analyse7.py --tiny
echo "tiny exit 0"
