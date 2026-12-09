#!/bin/sh
# P-5c, CPU code test: a random four-layer model; world 92 as cell iii (known two-word names), 93 as cell iv (made-up
# one-word names), with the names words2.json holds at that time. Nothing of it is a result. Everything goes to
# results/tiny_q4/. The folder must hold no earlier test files: this script deletes nothing.     sh tiny.sh
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
T=results/tiny_q4
$PY known.py --seed 98 --limit 240 --first 100
mv $T/known_98.json $T/known_99.json                                 # the name the fits read
for W in 92 93; do
  $PY fitb.py --arm V --seed 0 --world $W --steps 12 --accum 2
  $PY fitb.py --arm R --seed 0 --world $W --steps 12 --accum 2
  $PY fitb.py --arm V --seed 1 --world $W --steps 12 --accum 2
  $PY fitb.py --arm T --seed 0 --world $W --steps 3 --snap 3
  $PY read5.py --world $W
  $PY analyse5.py --world $W
done
$PY joint2.py --cells 92,93
$PY analyse5.py --selftest
$PY joint2.py --selftest
echo "tiny exit 0"
