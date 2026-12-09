#!/bin/sh
# V-17d, CPU code test: a random four-layer model of Qwen3.5's layer types, worlds 96 and 97, a few steps. Nothing of it is a result.
export V17_TINY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
mkdir -p results/logs results/fits results/adapters results/reads
find results -name 'tiny_*' -delete
$PY known.py --seed 98 --limit 240
$PY check.py --world 96 --tag tiny_ --mix tiny_known_98.json --steps 3
$PY fitb.py --arm V --seed 0 --world 96 --steps 12 --every 3 --decide 6 --tag tiny_ --mix tiny_known_98.json
for W in 96 97; do
  for spec in "V 1" "R 0" "T 0"; do
    set -- $spec
    if [ "$1" = "T" ]; then extra="--snap 3"; else extra=""; fi
    $PY fitb.py --arm $1 --seed $2 --world $W --steps 12 $extra --tag tiny_ --mix tiny_known_98.json
  done
done
$PY fitb.py --arm V --seed 0 --world 97 --steps 12 --tag tiny_ --mix tiny_known_98.json
$PY fitb.py --arm R --seed 1 --world 97 --steps 12 --tag tiny_ --mix tiny_known_98.json
$PY readb.py --world 96 --fits V_0,V_1,R_0,T17_0,T_0,bare --tag tiny_
$PY readb.py --world 97 --fits V_0,V_1,R_0,R_1,T17_0,T_0,bare --tag tiny_
$PY analyse.py --tag tiny_ --worlds 96,97
$PY analyse.py --selftest
find results -name 'tiny_*' -delete
echo "tiny exit 0"
