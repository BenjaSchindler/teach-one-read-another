#!/bin/sh
# P-9b (after W4's drive9.sh of P-9): one block per call.     sh drive9.sh BLOCK
#   read4   the readings of world 4 on Qwen3.5-2B: V_0, V_1, R_0, T17_0 (P-6's saved adapters, read only)   [card 0]
#   read5   the same four of world 5                                                                         [card 0]
#   norm    the update's size per layer and per kind of map                                                 [no card]
#   end     the analysis                                                                                    [no card]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q2
PY=python
cd "${P9B_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with P9B_HOME set
B=$1
echo "block $B model $V17_MODEL"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  read4) run read9.py --world 4 --fits V_0,V_1,R_0,T17_0 --lean9 ${P9B_NOFREE:+--nofree} ;;
  read5) run read9.py --world 5 --fits V_0,V_1,R_0,T17_0 --lean9 ${P9B_NOFREE:+--nofree} ;;
  norm)  run norm9.py ;;
  end)   run analyse9.py --worlds 4,5 --t 4,5 ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
