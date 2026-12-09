#!/bin/sh
# P-2, CPU code test: a random four-layer model of the model's layer types, read back through the loader; worlds 96 and
# 97, fits of a few steps, the readings, the analysis. Nothing of it is a result. Every run writes to a folder of its
# own, results/tiny_<RUN>_<model>/ (nothing is deleted).     sh tiny.sh RUN q4|q9 [noan]
export V17_TINY=$1 V17_MODEL=$2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
test -n "$1"; test -n "$2"
test ! -e "results/tiny_$1_$2"
CK=0; [ "$2" = "q9" ] && CK=1
$PY known.py --seed 98 --limit 240 --first 100
for W in 96 97; do
  $PY fitb.py --arm V --seed 0 --world $W --steps 12 --mix known_98.json --accum 2 --ckpt $CK
  $PY fitb.py --arm V --seed 1 --world $W --steps 12 --mix known_98.json --accum 2 --ckpt $CK
  $PY fitb.py --arm R --seed 0 --world $W --steps 12 --mix known_98.json --accum 2 --ckpt $CK
  $PY readp.py --world $W --src own
done
if [ "$3" = "noan" ]; then echo "tiny exit 0 (no analysis)"; exit 0; fi
$PY analyse.py --tiny
echo "tiny exit 0"
