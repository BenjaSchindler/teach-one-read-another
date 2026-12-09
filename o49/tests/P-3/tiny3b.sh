#!/bin/sh
# P-3b, CPU code test on the tiny folder of an earlier run (it needs that run's R16 and bare readings): two long_
# K16 fits and the null fit of a few steps, the readings with the took line at 0 (so that every reading runs), the
# analysis. Nothing of it is a result.   sh tiny3b.sh RUN      (results/tiny_<RUN>_q2 must exist)
export V17_TINY=$1 V17_MODEL=q2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
test -e "results/tiny_$1_q2/reads/R16_w96_f0.json"
for S in 0 1; do $PY fit3.py --cell K16 --seed $S --world 96 --steps 6 --every 3 --tag long_; done
$PY fit3.py --cell RK16 --seed 0 --world 96 --steps 6 --tag long_
$PY read3b.py --world 96 --fits K16_0,K16_1,RK16_0,bare --tag long_ --line 0.0
$PY analyse3b.py --tiny
echo "tiny 3b exit 0"
