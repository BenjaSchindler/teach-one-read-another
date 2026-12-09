#!/bin/sh
# P-5c (P-5b's driver): one block per call, each process after the other on one card.   sh drive.sh BLOCK   (through launch.sh, which gives P5_WORLD)
#   kcheck    the bare model's readings of which names it knows (before the freeze)
#   fa        a cell's world (9: cell iii, 10: cell iv): V_0, R_0        fb   the same world: V_1, then T to its 17 passes
#   read      the same world: the readings of the four adapters and of the bare model
#   end       the analysis of each cell, then the joint reading and the dose arm (no card)
# One process per fit; no reading is chained to a fit.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${P5_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>-w<world>.sh) with P5_HOME set
B=$1
W=${P5_WORLD:-9}
echo "block $B world $W"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  kcheck)   run knowncheck.py ;;
  fa)       run fitb.py --arm V --seed 0 --world $W --steps 816 --accum 2; run fitb.py --arm R --seed 0 --world $W --steps 816 --accum 2 ;;
  fb)       run fitb.py --arm V --seed 1 --world $W --steps 816 --accum 2; run fitb.py --arm T --seed 0 --world $W --steps 204 --snap 204 ;;
  read)     run read5.py --world $W ;;
  end)      run analyse5.py --world 9; run analyse5.py --world 10; run joint2.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
