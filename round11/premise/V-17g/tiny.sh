#!/bin/sh
# V-17g (V-17f's file), CPU code test: a random four-layer model of the chosen family, worlds 96 and 97, a few steps. Nothing of it
# is a result. Everything goes to results/tiny_<model>/, emptied first.     sh tiny.sh q4|q2|g2
export V17_TINY=1 V17_MODEL=${1:-q4} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
T=results/tiny_$V17_MODEL
if [ -d "$T" ]; then find "$T" -type f -delete; fi
if [ -d "$T" ]; then find "$T" -depth -type d -empty -delete; fi      # the scripts must make their own folders
$PY known.py --seed 98 --limit 240 --first 100
$PY check.py --world 96 --mix known_98.json --steps 3
$PY fitb.py --arm V --seed 0 --world 96 --steps 12 --every 3 --decide 6 --mix known_98.json --tag dev_ --accum 2
for W in 96 97; do
  $PY fitb.py --arm V --seed 0 --world $W --steps 12 --mix known_98.json
  $PY fitb.py --arm V --seed 1 --world $W --steps 12 --mix known_98.json --accum 2
  $PY fitb.py --arm R --seed 0 --world $W --steps 12 --mix known_98.json
  $PY fitb.py --arm T --seed 0 --world $W --steps 3 --snap 3
done
$PY fitb.py --arm R --seed 1 --world 97 --steps 12 --mix known_98.json
$PY readb.py --world 96 --lean --target 0.02
$PY readb.py --world 97 --fits V_0,V_1,R_0,R_1,T17_0,bare --lean --target 0.02
$PY analyse.py --worlds 96,97
$PY analyse.py --selftest
find "$T" -type f -delete
echo "tiny exit 0"
