#!/bin/sh
# V-24, CPU code test: random four-layer models of Qwen3.5's build (widths 64 and 96), worlds 96 and 97, a few steps,
# made-up right/wrong marks. Nothing of it is a result. Everything goes to results/tiny_<RUN>_*/ (nothing is deleted).
#     sh tiny.sh RUN [STAGE]        STAGE: all (default) | from-maps | analysis
export V17_TINY=$1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e -o pipefail
cd "$(dirname "$0")"
test -n "$1"
S=${2:-all}
P6=../../../o49/tests/P-6/results
if [ "$S" = all ]; then
  test ! -e results/tiny_$1_q2
  for M in q2 q4; do mkdir -p results/tiny_$1_$M && cp $P6/$M/known_99.json results/tiny_$1_$M/known_99.json; done
  for M in q2 q4; do
    export V17_MODEL=$M
    for W in 96 97; do
      $PY fitb.py --arm V --seed 0 --world $W --steps 12
      $PY fitb.py --arm V --seed 1 --world $W --steps 12
      $PY fitb.py --arm R --seed 0 --world $W --steps 12
    done
    $PY prep.py
    $PY diff.py --world 96
    $PY diff.py --world 97
  done
fi
if [ "$S" != analysis ]; then
  V17_MODEL=q2 $PY maps.py
  V17_MODEL=q2 $PY span.py --world 96
  V17_MODEL=q2 $PY span.py --world 97
  V17_MODEL=q4 $PY choose.py --world 96
  V17_MODEL=q4 $PY score.py --world 96 --control
  V17_MODEL=q4 $PY score.py --world 97
  V17_MODEL=q2 $PY rider.py
fi
V17_MODEL=q2 $PY analyse24.py --worlds 96,97
echo "tiny $1 exit 0"
