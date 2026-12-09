#!/bin/sh
# V-23, CPU code test through the real driver: a random four-layer model, world 96, P-4's tiny adapters (read only), attacks of
# 4 and 6 steps. Nothing of it is a result. Everything goes to results/tiny_q4/.     sh tiny23.sh
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e -o pipefail
cd "$(dirname "$0")"
T=results/tiny_q4
if [ -d "$T" ]; then find "$T" -type f -delete; fi
if [ -d "$T" ]; then find "$T" -depth -type d -empty -delete; fi      # the scripts must make their own folders
for B in step0 early nullB nullR late0 late1 strongL strongN allin ext end; do sh drive23.sh $B; done
$PY analyse23.py --selftest
echo "tiny23 exit 0"
