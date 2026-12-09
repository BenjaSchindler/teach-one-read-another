#!/bin/sh
# P-9b, CPU code test: a random four-layer model of Qwen3.5's build, worlds 96 and 97, a few steps. Nothing of it is a
# result. Everything goes to results/tiny_<RUN>_q2/ (nothing is deleted).     sh tiny9.sh RUN
export V17_TINY=$1 V17_MODEL=q2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
test -n "$1"
T=results/tiny_$1_q2
test ! -e "$T"
mkdir -p "$T" && cp ../P-6/results/q2/known_99.json "$T/known_99.json"
for W in 96 97; do
  $PY fitb.py --arm V --seed 0 --world $W --steps 12
  $PY fitb.py --arm V --seed 1 --world $W --steps 12
  $PY fitb.py --arm R --seed 0 --world $W --steps 12
  $PY fitb.py --arm T --seed 0 --world $W --steps 3 --snap 3
  $PY read9.py --world $W --fits V_0,V_1,R_0,T17_0 --lean9
done
$PY analyse9.py --worlds 96,97 --t 96,97
$PY -c "
import os, norm9
T = '$T'
names = {4: 96, 5: 97}
files = [(f'{a}_w{w}_f{s}', os.path.join(T, 'adapters', f'{a}_w{names[w]}_f{s}.safetensors')) for w in (4, 5) for a, s in (('V', 0), ('V', 1), ('R', 0), ('T17', 0))]
norm9.main(files, T)"
echo "tiny9 $1 exit 0"
