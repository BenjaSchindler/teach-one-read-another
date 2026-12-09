#!/bin/sh
# V-25, CPU code test: a random four-layer model with random adapters. Nothing of it is a result; everything goes to
# results/tiny_q4/. This script deletes nothing.     sh tiny.sh [gate|edit]
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
$PY gate.py --selftest
$PY gate.py --read
$PY gate.py --analyse
echo "tiny exit 0"
