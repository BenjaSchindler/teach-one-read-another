#!/bin/sh
# V-17d: one block per call, each process after the other on card 1.   sh drive.sh BLOCK
#   devA    dev world 99, nothing scored: the facts this model knows and its verdict on them; the mask, padding and timing checks
#   devB    dev world 99: the verdict fit, ended at step 816 if it took (0.95), else run to 1,632
#   devC    dev world 99: the readings of the dev fit and of the bare model (the control span)
#   w1fits / w2fits   the scored fits of world 1 / 2: V_0, R_0, V_1, T_0 with its snapshot, one process each; no reading chained
#   w1read / w2read   the readings of world 1 / 2
#   r1fits  the second R fit of both worlds (only if the cap holds: plan, section 6);  r1read  its readings
#   end     the analysis and the tables (no card)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
cd "${V17D_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with V17D_HOME set
B=$1
SNAP=204                                 # T's snapshot: a quarter of the steps (17 passes of its 192 rows at 816 steps)
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
fits() { run fitb.py --arm V --seed 0 --world $1; run fitb.py --arm R --seed 0 --world $1; run fitb.py --arm V --seed 1 --world $1
         run fitb.py --arm T --seed 0 --world $1 --snap $SNAP; }
case "$B" in
  devA)    run known.py --seed 99; run check.py --world 99 --mix known_99.json --steps 20 ;;
  devB)    run fitb.py --arm V --seed 0 --world 99 --steps 1632 --every 136 --decide 816 --tag dev_ ;;
  devC)    run readb.py --world 99 --fits V_0,bare --tag dev_ ;;
  w1fits)  fits 1 ;;
  w2fits)  fits 2 ;;
  w1read)  run readb.py --world 1 ;;
  w2read)  run readb.py --world 2 ;;
  r1fits)  run fitb.py --arm R --seed 1 --world 1; run fitb.py --arm R --seed 1 --world 2 ;;
  r1read)  run readb.py --world 1 --fits R_1; run readb.py --world 2 --fits R_1 ;;
  end)     run analyse.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
