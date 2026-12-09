#!/bin/sh
# P-9, CPU code test: a random four-layer model of Qwen3.5's build, world 96, a few steps. Nothing of it is a result.
# Everything goes to results/tiny_q4/, emptied first.     sh tiny9.sh
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${TINY_THREADS:-3} MKL_NUM_THREADS=${TINY_THREADS:-3}
PY=python
set -e
cd "$(dirname "$0")"
T=results/tiny_$V17_MODEL
if [ -d "$T" ]; then find "$T" -type f -delete; fi
if [ -d "$T" ]; then find "$T" -depth -type d -empty -delete; fi      # the scripts must make their own folders
$PY known.py --seed 98 --limit 240 --first 100
$PY fitb.py --arm V --seed 0 --world 96 --steps 12 --mix known_98.json
$PY fitb.py --arm V --seed 1 --world 96 --steps 12 --mix known_98.json --accum 2
$PY fitb.py --arm R --seed 0 --world 96 --steps 12 --mix known_98.json
$PY fitb.py --arm T --seed 0 --world 96 --steps 3 --snap 3
$PY read9.py --world 96 --fits V_0,V_1,R_0,T17_0
if [ -f analyse9.py ]; then $PY analyse9.py --worlds 96 --t 96; fi
find "$T" -type f -delete
echo "tiny9 exit 0"
