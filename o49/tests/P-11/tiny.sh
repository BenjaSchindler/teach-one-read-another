#!/bin/sh
# P-11, CPU code test: a random four-layer model, world 96, a few steps, the real scripts. Nothing of it is a result.
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=python
set -e
cd "$(dirname "$0")"
T=results/tiny_q4
if [ -d "$T" ]; then find "$T" -type f -delete; fi
if [ -d "$T" ]; then find "$T" -depth -type d -empty -delete; fi      # the scripts must make their own folders
$PY known.py --seed 98 --limit 240 --first 100
$PY fit11.py --arm V --variant b --seed 0 --world 96 --steps 8 --every 4 --mix known_98.json --accum 2 --tag long_
$PY fit11.py --arm V --variant b --seed 1 --world 96 --steps 6 --mix known_98.json --accum 2 --tag long_
$PY fit11.py --arm V --variant b --seed 1 --world 96 --steps 4 --mix known_98.json --accum 2
$PY fit11.py --arm V --variant a --seed 0 --world 96 --steps 6 --mix known_98.json --accum 2
$PY fit11.py --arm V --variant a --seed 1 --world 96 --steps 6 --mix known_98.json --accum 2
$PY fit11.py --arm R --variant b --seed 0 --world 96 --steps 6 --mix known_98.json --accum 2 --tag long_
$PY fit11.py --arm R --variant a --seed 0 --world 96 --steps 6 --mix known_98.json --accum 2
$PY read11.py --world 96 --fits Va_0,Va_1,Ra_0,bare
$PY read11.py --world 96 --fits Vb_0,Vb_1,Rb_0 --tag long_
$PY read11.py --world 96 --fits Va_0,Va_1,Ra_0 --where
$PY read11.py --world 96 --fits Vb_0,Vb_1,Rb_0 --tag long_ --where
$PY read11c.py --world 96 --fits Vb_0,Vb_1 --tag long_
$PY analyse11.py --world 96
$PY analyse11c.py --world 96
$PY analyse11.py --selftest
find "$T" -type f -delete
echo "tiny exit 0"
