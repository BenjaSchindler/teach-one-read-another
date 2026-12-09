#!/bin/sh
# P-6, CPU code test: a random four-layer model of the model's layer types; worlds 96 and 97, a few steps; the scored
# lists of known facts. Nothing of it is a result. results/tiny_<RUN>_<model>/ (nothing is deleted).
#   sh tiny.sh RUN q2     the 2B's chain: fits, readings, V-17f's analysis        sh tiny.sh RUN q4     the TK fit and its reading
export V17_TINY=$1 V17_MODEL=$2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
test -n "$1"; test -n "$2"
test ! -e "results/tiny_$1_$2"
mkdir -p "results/tiny_$1_$2" && cp "results/$2/known_99.json" "results/tiny_$1_$2/known_99.json"
if [ "$2" = "q2" ]; then
  for W in 96 97; do
    $PY fitb.py --arm V --seed 0 --world $W --steps 12
    $PY fitb.py --arm V --seed 1 --world $W --steps 12
    $PY fitb.py --arm R --seed 0 --world $W --steps 12
    $PY fitb.py --arm T --seed 0 --world $W --steps 3 --snap 3
    $PY readb.py --world $W --fits V_0,V_1,R_0,T17_0,bare --lean
  done
  $PY analyse.py --worlds 96,97 --ref none
else
  for W in 96 97; do
    $PY fitb.py --arm V --seed 0 --world $W --steps 6 --accum 2; $PY fitb.py --arm V --seed 1 --world $W --steps 6 --accum 2; $PY fitb.py --arm R --seed 0 --world $W --steps 6 --accum 2
    $PY fitb.py --arm T --seed 0 --world $W --steps 3 --snap 3
    $PY readb.py --world $W --fits V_0,V_1,R_0,T17_0,bare --lean
  done
  $PY fitb.py --arm T --half --seed 0 --world 96 --steps 3 --accum 2
  $PY readb.py --world 96 --fits TK_0 --lean
  $PY analyse.py --worlds 96,97 --ref none
fi
echo "tiny $1 $2 exit 0"
