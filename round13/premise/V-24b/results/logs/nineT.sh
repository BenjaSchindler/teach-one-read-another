#!/bin/sh
# V-24b: one block per call.     sh drive.sh BLOCK
#   two     Qwen3.5-2B: the value-loss fits of worlds 4 and 5 made again (P-6's recipe and seed), then every 2B fit's
#           own and own-donor readings (the 2B's own denominators)                                           [card 0]
#   four    Qwen3.5-4B: W4's value-loss fit of world 4 (P-9, read only); arm a (value-loss, 2B into 4B)       [card 0]
#   nine    Qwen3.5-9B: the bare passes                                                                       [card 0]
#   maps    the 2B-9B and 4B-2B maps and control pairs                                                        [no card]
#   nineV   arm bV (verdict, 2B into 9B)          nineT   arm bT (value-loss, 2B into 9B)                     [card 0]
#   rev     arm c (verdict, 4B into 2B)                                                                       [card 0]
#   end     the analysis                                                                                      [no card]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${V24_PY:-python}      # V24_PY=echo prints the commands (a dry run of the driver)
cd "${V24B_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with V24B_HOME set
B=$1
P9=$(cd ../../../o49/tests/P-9/results/q4/adapters && pwd)
echo "block $B"
run() { M=$1; shift; echo "== $M $* ($(date +%H:%M:%S))"; V17_MODEL=$M $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  two)   run q2 fitb.py --arm T --seed 0 --world 4 --steps 204 --snap 204
         run q2 fitb.py --arm T --seed 0 --world 5 --steps 204 --snap 204
         run q2 diffb.py --world 4 --new T17_0 --old V_0,V_1,R_0
         run q2 diffb.py --world 5 --new T17_0 --old V_0,V_1,R_0 ;;
  four)  run q4 diffb.py --world 4 --new T17_0 --adir "$P9"
         run q4 arm.py --arm a --worlds 4,5 ;;
  nine)  export V17_BS=48,24,40,16; run q9 prep9.py ;;
  maps)  export CUDA_VISIBLE_DEVICES=; run q2 mapsb.py --src q2 --tgt q9; run q2 mapsb.py --src q4 --tgt q2 ;;
  nineV) export V17_BS=48,24,40,16; run q9 arm.py --arm bV --worlds 4,5 ;;
  nineT) export V17_BS=48,24,40,16; run q9 arm.py --arm bT --worlds 4,5 ;;
  rev)   run q2 arm.py --arm c --worlds 4,5 ;;
  end)   export CUDA_VISIBLE_DEVICES=; run q2 analyseb.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
