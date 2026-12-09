#!/bin/sh
# V-17h, CPU code test (W4's tiny.sh of V-17f, changed): a random four-layer model of the 9B's layer types with an untied
# head, read back through the loader; worlds 96 and 97, a few steps. Nothing of it is a result. Every run writes to a
# folder of its own, results/tiny_<RUN>_q9/ (nothing is deleted).     sh tiny.sh RUN [part]
export V17_TINY=$1 V17_MODEL=q9 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
test -n "$1"
test ! -e "results/tiny_$1_q9"
$PY known.py --seed 98 --limit 240 --first 100
$PY check.py --world 96 --mix known_98.json --steps 2 --configs c1,c4,n2,n16
$PY fitb.py --arm V --seed 0 --world 96 --steps 12 --every 3 --decide 6 --mix known_98.json --tag dev_ --accum 2 --ckpt 1
for W in 96 97; do
  $PY fitb.py --arm V --seed 0 --world $W --steps 12 --mix known_98.json --accum 4 --ckpt 1
  $PY fitb.py --arm V --seed 1 --world $W --steps 12 --mix known_98.json --accum 16
  $PY fitb.py --arm R --seed 0 --world $W --steps 12 --mix known_98.json --accum 4 --ckpt 1
  $PY fitb.py --arm T --seed 0 --world $W --steps 3 --snap 3 --accum 2 --ckpt 1
done
$PY readb.py --world 96 --lean --target 0.02
$PY readb.py --world 97 --lean --target 0.02
if [ "$2" = "noan" ]; then echo "tiny exit 0 (no analysis)"; exit 0; fi
$PY analyse.py --worlds 96,97 --ref none
$PY analyse.py --worlds 96 --ref none
$PY analyse.py --selftest
echo "tiny exit 0"
