#!/bin/sh
# P-5, CPU code test: a random four-layer model, worlds 96 (as the dev world) and 97 (as the scored one), a few
# steps. Nothing of it is a result. Everything goes to results/tiny_q4/, emptied first.     sh tiny.sh [fits|all]
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
T=results/tiny_q4
if [ -z "$P5_KEEP" ]; then      # P5_KEEP=1: nothing is deleted (the folder must then hold no earlier test files)
  if [ -d "$T" ]; then find "$T" -type f -delete; fi
  if [ -d "$T" ]; then find "$T" -depth -type d -empty -delete; fi      # the scripts must make their own folders
fi
$PY known.py --seed 98 --limit 240 --first 100
mv $T/known_98.json $T/known_99.json                                 # the name the fits read
$PY fitb.py --arm V --seed 0 --world 96 --steps 12 --every 3 --decide 6 --tag dev_ --accum 2
$PY fitb.py --arm T --seed 0 --world 96 --steps 3 --snap 3 --tag dev_
$PY read5.py --world 96 --fits V_0,T17_0,bare --tag dev_
$PY read5.py --world 96 --fits V_0,bare --tag dev_ --part judge
$PY fitb.py --arm V --seed 0 --world 97 --steps 12 --accum 2
$PY fitb.py --arm R --seed 0 --world 97 --steps 12 --accum 2
$PY fitb.py --arm V --seed 1 --world 97 --steps 12 --accum 2
$PY fitb.py --arm T --seed 0 --world 97 --steps 3 --snap 3
$PY read5.py --world 97
if [ "${1:-all}" = "all" ]; then
  $PY analyse5.py --world 96 --dev
  $PY analyse5.py --world 97
  $PY fitb.py --arm R --seed 1 --world 97 --steps 12 --accum 2
  $PY read5.py --world 97 --fits R_1
  $PY analyse5.py --world 97
  $PY analyse5.py --selftest
fi
if [ -z "$P5_KEEP" ]; then find "$T" -type f -delete; fi
echo "tiny exit 0"
