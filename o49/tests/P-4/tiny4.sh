#!/bin/sh
# P-4, CPU code test through the real driver: a random four-layer model, world 96, a few steps. Nothing of it is a result.
# Everything goes to results/tiny_q4/. The untagged R and T fits and readings stand in for V-17f's saved ones.     sh tiny4.sh
export V17_TINY=1 V17_MODEL=q4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
set -e
cd "$(dirname "$0")"
T=results/tiny_q4
if [ -d "$T" ]; then find "$T" -type f -delete; fi
if [ -d "$T" ]; then find "$T" -depth -type d -empty -delete; fi      # the scripts must make their own folders
$PY known.py --seed 98 --limit 240 --first 100
$PY fitb.py --arm R --seed 0 --world 96 --steps 12 --mix known_98.json
$PY fitb.py --arm T --seed 0 --world 96 --steps 3 --snap 3
$PY readb.py --world 96 --fits R_0,T17_0,bare --lean --target 0.02
for C in ${TINY_CELLS:-first rest r8}; do
  V17_PARTS=1,2 sh drive4.sh mem:$C
  sh drive4.sh fit:$C:V0
  V17_ACCUM=1 sh drive4.sh fit:$C:V1
  F=V_0,V_1,bare
  case $C in first|rest|rest-long) sh drive4.sh fit:$C:R0; F=V_0,V_1,R_0,bare ;; esac
  V17_FITS=$F sh drive4.sh read:$C
  sh drive4.sh end:$C
done
$PY analyse.py --selftest
echo "tiny4 exit 0"
