#!/bin/sh
# P-3, CPU code test: a random four-layer model of the model's layer types; world 96, fits of a few steps of every
# cell, the readings, the analysis. Nothing of it is a result. results/tiny_<RUN>_<model>/ (nothing is deleted).
#   sh tiny.sh RUN q2|q4
export V17_TINY=$1 V17_MODEL=$2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
test -n "$1"; test -n "$2"
test ! -e "results/tiny_$1_$2"
mkdir -p "results/tiny_$1_$2" && cp "results/$2/known_99.json" "results/tiny_$1_$2/known_99.json"   # the scored known facts (a short tiny list held one relation only: run a)
if [ "$2" = "q2" ]; then
  for C in V0 V2 V5 V16 K16 L16 D16; do for S in 0 1; do $PY fit3.py --cell $C --seed $S --world 96 --steps 6 --every 3; done; done
  $PY fit3.py --cell R0 --seed 0 --world 96 --steps 6; $PY fit3.py --cell R16 --seed 0 --world 96 --steps 6
  $PY read3.py --world 96 --fits V0_0,V0_1,V2_0,V2_1,V5_0,V5_1,V16_0,V16_1,K16_0,K16_1,L16_0,L16_1,D16_0,D16_1,R0_0,R16_0,bare
else
  for C in V0 L16; do for S in 0 1; do A=1; [ "$C" = "L16" ] && A=2; $PY fit3.py --cell $C --seed $S --world 96 --steps 6 --accum $A; done; done
  $PY fit3.py --cell R0 --seed 0 --world 96 --steps 6
  $PY fit3.py --cell V16 --seed 0 --world 96 --steps 6 --accum 2; $PY fit3.py --cell V16 --seed 1 --world 96 --steps 6 --accum 2; $PY fit3.py --cell R16 --seed 0 --world 96 --steps 6 --accum 2
  $PY read3.py --world 96 --fits V0_0,V0_1,L16_0,L16_1,R0_0,V16_0,V16_1,R16_0,bare
  T="results/tiny_$1_$2"; mkdir "$T/src"                       # the reference path: adapters of another folder, W4's names
  cp "$T/adapters/V16_w96_f0.safetensors" "$T/src/V_w96_f0.safetensors"; cp "$T/adapters/V16_w96_f1.safetensors" "$T/src/V_w96_f1.safetensors"
  cp "$T/adapters/R16_w96_f0.safetensors" "$T/src/R_w96_f0.safetensors"
  $PY read3.py --world 96 --fits V_0,V_1,R_0 --src "$T/src"
fi
echo "tiny readings exit 0"
