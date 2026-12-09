#!/bin/sh
# P-5: one block per call, each process after the other on one card.   sh drive.sh BLOCK   (through launch.sh)
#   devfit   dev world 98, nothing scored: the verdict fit, ended at step 816 if it took (0.95), else run to 1,632; then the value fit to 17 passes
#   devread  dev world 98: the readings of the dev fits and of the bare model
#   fa       scored world: V_0, R_0          fb   scored world: V_1, then T to its 17 passes     (one process each; no reading chained)
#   read     scored world: the readings of the four adapters and of the bare model
#   r1       (only under the plan's rule) the second R fit;   r1read  its readings
#   end      the analysis and the tables (no card)
# P5_WORLD (the scored world) and P5_STEPS (816, or what the dev stage fixed) are frozen in the plan and given by launch.sh.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${P5_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with P5_HOME set
B=$1
W=${P5_WORLD:-6}; STEPS=${P5_STEPS:-816}
SNAP=$((STEPS / 4))                      # T ends after a quarter of the steps: 17 passes of its 192 rows at 816 steps
echo "block $B world $W steps $STEPS"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  devfit)  run fitb.py --arm V --seed 0 --world 98 --steps 1632 --every 136 --decide 816 --tag dev_ --accum 2
           run fitb.py --arm T --seed 0 --world 98 --steps 204 --snap 204 --tag dev_ ;;
  devread) run read5.py --world 98 --fits V_0,T17_0,bare --tag dev_ ;;
  devjudge) run read5.py --world 98 --fits V_0,bare --tag dev_ --part judge ;;
  fa)      run fitb.py --arm V --seed 0 --world $W --steps $STEPS --accum 2; run fitb.py --arm R --seed 0 --world $W --steps $STEPS --accum 2 ;;
  fb)      run fitb.py --arm V --seed 1 --world $W --steps $STEPS --accum 2; run fitb.py --arm T --seed 0 --world $W --steps $SNAP --snap $SNAP ;;
  read)    run read5.py --world $W ;;
  r1)      run fitb.py --arm R --seed 1 --world $W --steps $STEPS --accum 2 ;;
  r1read)  run read5.py --world $W --fits R_1 ;;
  end)     run analyse5.py --world $W ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
