#!/bin/sh
# P-5b: one block per call, each process after the other on one card.   sh drive.sh BLOCK   (through launch.sh, which gives P5_WORLD)
#   fa        a cell's world (7: cell i, 8: cell ii): V_0, R_0        fb   the same world: V_1, then T to its 17 passes
#   read      the same world: the readings of the four adapters and of the bare model
#   dose      world 6 (P-5's): the verdict fit of seed 0 run to 1,632 steps, its adapter also kept at step 816
#   doseread  world 6: the readings of the long fit and of its snapshot
#   end       the analysis of each cell, then the joint reading and the dose arm (no card)
# One process per fit; no reading is chained to a fit.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${P5_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>-w<world>.sh) with P5_HOME set
B=$1
W=${P5_WORLD:-7}
echo "block $B world $W"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  fa)       run fitb.py --arm V --seed 0 --world $W --steps 816 --accum 2; run fitb.py --arm R --seed 0 --world $W --steps 816 --accum 2 ;;
  fb)       run fitb.py --arm V --seed 1 --world $W --steps 816 --accum 2; run fitb.py --arm T --seed 0 --world $W --steps 204 --snap 204 ;;
  read)     run read5.py --world $W ;;
  dose)     run fitb.py --arm V --seed 0 --world 6 --steps 1632 --every 816 --keep 816 --tag dose_ --accum 2 ;;
  doseread) run read5.py --world 6 --fits V_0,V816_0 --tag dose_ ;;
  end)      run analyse5.py --world 7; run analyse5.py --world 8; run joint.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
