#!/bin/sh
# P-5b, CPU code test: a random four-layer model; world 94 as cell i (pool of 32, two words), 95 as cell ii (one
# owner, one word), 97 as the dose arm's world. Nothing of it is a result. Everything goes to results/tiny_q4/.
# The folder must hold no earlier test files: this script deletes nothing.     sh tiny.sh
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
T=results/tiny_q4
$PY known.py --seed 98 --limit 240 --first 100
mv $T/known_98.json $T/known_99.json                                 # the name the fits read
for W in 94 95; do
  $PY fitb.py --arm V --seed 0 --world $W --steps 12 --accum 2
  $PY fitb.py --arm R --seed 0 --world $W --steps 12 --accum 2
  $PY fitb.py --arm V --seed 1 --world $W --steps 12 --accum 2
  $PY fitb.py --arm T --seed 0 --world $W --steps 3 --snap 3
  $PY read5.py --world $W
  $PY analyse5.py --world $W
done
$PY fitb.py --arm R --seed 0 --world 97 --steps 12 --accum 2          # stands for P-5's scrambled fit of the dose world
$PY read5.py --world 97 --fits R_0
$PY fitb.py --arm V --seed 0 --world 97 --steps 12 --every 6 --keep 6 --tag dose_ --accum 2
$PY read5.py --world 97 --fits V_0,V6_0 --tag dose_
$PY joint.py --cells 94,95 --dose 97 --keep 6 --p5reads $T/reads
$PY analyse5.py --selftest
$PY joint.py --selftest
echo "tiny exit 0"
