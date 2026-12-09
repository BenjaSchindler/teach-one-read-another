#!/bin/sh
# P-7: one block per call on card 0, every fit and every reading a process of its own.   sh drive.sh BLOCK
#   dev    dev world 99, nothing scored: one fit of arm M and one of arm A with their curves, then their readings and the bare model's
#   w7a    scored world 7: the fits M_0, M_1, R_0
#   w7b    scored world 7: the fits A_0, A_1, then the readings of the five fits and of the bare model
#   end    the analysis and the tables (no card)
export V17_MODEL=q2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
cd "${P7_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with P7_HOME set
B=$1
echo "block $B"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  dev)  run fit7.py --arm M --seed 0 --world 99 --every 136 --tag dev_
        run fit7.py --arm A --seed 0 --world 99 --every 136 --tag dev_
        run read7.py --world 99 --fits M_0,A_0,bare --tag dev_ ;;
  w7a)  run fit7.py --arm M --seed 0 --world 7
        run fit7.py --arm M --seed 1 --world 7
        run fit7.py --arm R --seed 0 --world 7 ;;
  w7b)  run fit7.py --arm A --seed 0 --world 7
        run fit7.py --arm A --seed 1 --world 7
        run read7.py --world 7 ;;
  end)  run analyse7.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
