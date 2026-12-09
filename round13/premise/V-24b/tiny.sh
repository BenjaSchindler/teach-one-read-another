#!/bin/sh
# V-24b, CPU code test on V-24's CPU test run `c` (random four-layer models; widths 64, 96, 80), worlds 96 and 97.
# Nothing of it is a result. Everything goes to results/tiny_<RUN>_*/ (nothing is deleted).     sh tiny.sh RUN [analysis]
export V17_TINY=$1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e -o pipefail
cd "$(dirname "$0")"
test -n "$1"
if [ "${2:-all}" = all ]; then
  test ! -e results/tiny_$1_q2
  for W in 96 97; do V17_MODEL=q2 $PY fitb.py --arm T --seed 0 --world $W --steps 3 --snap 3; done
  for W in 96 97; do V17_MODEL=q2 $PY diffb.py --world $W --new T17_0 --old V_0,V_1,R_0; done
  V17_MODEL=q4 $PY fitb.py --arm T --seed 0 --world 96 --steps 3 --snap 3
  V17_MODEL=q4 $PY diffb.py --world 96 --new T17_0
  V17_MODEL=q4 $PY arm.py --arm a --worlds 96,97
  V17_MODEL=q9 $PY prep9.py
  V17_MODEL=q2 $PY mapsb.py --src q2 --tgt q9
  V17_MODEL=q2 $PY mapsb.py --src q4 --tgt q2
  V17_MODEL=q9 $PY arm.py --arm bV --worlds 96,97
  V17_MODEL=q9 $PY arm.py --arm bT --worlds 96,97
  V17_MODEL=q2 $PY arm.py --arm c --worlds 96,97
fi
V17_MODEL=q2 $PY analyseb.py --worlds 96,97
echo "tiny $1 exit 0"
