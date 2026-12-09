#!/bin/sh
# P-6 (after V-17h's driver): one block per call on card 0, every fit and every reading a process of its own.   sh drive.sh BLOCK
#   dev      Qwen3.5-2B, dev world 99, nothing scored: a verdict fit with its curve, a value-loss fit, their readings and the bare model's
#   devk     Qwen3.5-4B, dev world 99, nothing scored: the value-loss fit with the known-fact half and its reading (does it learn its values)
#   w4a w5a  Qwen3.5-2B, a scored world: V_0, V_1, R_0, then T (204 steps, saved as T and T17)
#   w4read w5read   the readings of a world (V_0, V_1, R_0, T17_0, bare)
#   k4       Qwen3.5-4B, world 4: the value-loss fit with the known-fact half (TK, 204 steps, 32 rows a step in two parts) and its reading
#   end      the 2B's analysis by V-17f's lines, then the comparisons (no card)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
cd "${P6_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with P6_HOME set
B=$1
export V17_MODEL=q2
case "$B" in k4|devk) export V17_MODEL=q4 ;; esac
echo "block $B model $V17_MODEL"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
W=$(echo "$B" | sed -n 's/^w\([0-9]*\).*/\1/p')
case "$B" in
  dev)     run fitb.py --arm V --seed 0 --world 99 --steps 816 --every 272 --tag dev_
           run fitb.py --arm T --seed 0 --world 99 --steps 204 --snap 204 --tag dev_
           run readb.py --world 99 --fits V_0,T17_0,bare --tag dev_ --lean ;;
  devk)    run fitb.py --arm T --half --seed 0 --world 99 --steps 204 --accum 2 --tag dev_
           run readb.py --world 99 --fits TK_0 --tag dev_ --lean ;;
  w?a)     run fitb.py --arm V --seed 0 --world $W --steps 816
           run fitb.py --arm V --seed 1 --world $W --steps 816
           run fitb.py --arm R --seed 0 --world $W --steps 816
           run fitb.py --arm T --seed 0 --world $W --steps 204 --snap 204 ;;
  w?read)  run readb.py --world $W --fits V_0,V_1,R_0,T17_0,bare --lean ;;
  k4)      run fitb.py --arm T --half --seed 0 --world 4 --steps 204 --accum 2
           run readb.py --world 4 --fits TK_0 --lean ;;
  end)     run analyse.py --worlds 4,5 --ref none
           run analyse6.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
