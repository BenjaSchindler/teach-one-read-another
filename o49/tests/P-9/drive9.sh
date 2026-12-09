#!/bin/sh
# P-9: one block per call.     sh drive9.sh BLOCK
#   fitT    the one new fit: the value-loss fit T of world 4 under the V-17 recipe (204 steps, batches of 16, fit seed 0)   [card]
#   read4   the readings of world 4: V_0, V_1, R_0 (V-17f's saved adapters) and T17_0 (this folder's)                     [card]
#   read5   the readings of world 5: V_0, V_1, R_0 (V-17f's saved adapters)                                               [card]
#   norm    part 1: the update's size per layer and per kind of map                                                      [no card]
#   end     the analysis                                                                                                 [no card]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${V17F_HOME:-$(dirname "$0")}"
B=$1
echo "block $B"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  fitT)  run fitb.py --arm T --seed 0 --world 4 --steps 204 --snap 204 ;;
  read4) run read9.py --world 4 --fits V_0,V_1,R_0,T17_0 ${V17_NOFREE:+--nofree} ;;
  read5) run read9.py --world 5 --fits V_0,V_1,R_0 ${V17_NOFREE:+--nofree} ;;
  norm)  run norm9.py ;;
  end)   run analyse9.py --worlds 4,5 --t 4 ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
