#!/bin/sh
# P-10, CPU code test: a random four-layer model, worlds 96 and 97, a few steps, the real scripts. Nothing of it is a
# result. Everything goes to results/tiny_q4/, emptied first.     sh tiny.sh
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=python
set -e
cd "$(dirname "$0")"
T=results/tiny_q4
if [ -d "$T" ]; then find "$T" -type f -delete; fi
if [ -d "$T" ]; then find "$T" -depth -type d -empty -delete; fi      # the scripts must make their own folders
$PY known.py --seed 98 --limit 240 --first 100
for W in 96 97; do
  $PY fitc.py --arm V --seed 0 --world $W --steps 8 --mix known_98.json --accum 2
  $PY fitc.py --arm V --seed 1 --world $W --steps 8 --mix known_98.json --accum 2
  $PY fitc.py --arm R --seed 0 --world $W --steps 8 --mix known_98.json --accum 2
done
$PY fitc.py --arm S --seed 0 --world 96 --steps 8 --mix known_98.json --accum 2
$PY fitc.py --arm S --seed 1 --world 96 --steps 8 --mix known_98.json --accum 2
$PY readc.py --world 96 --fits V_0,V_1,R_0,bare
$PY readc.py --world 97 --fits V_0,V_1,R_0,bare
$PY readc.py --world 96 --fits S_0,S_1
$PY analyse.py --worlds 96,97 --cworld 96
$PY analyse.py --selftest
find "$T" -type f -delete
echo "tiny exit 0"
