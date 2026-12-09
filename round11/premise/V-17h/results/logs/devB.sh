#!/bin/sh
# V-17h (after W4's drive.sh of V-17f): one block per call, each process after the other on card 0.   sh drive.sh BLOCK
#   devA    dev world 99, nothing scored: can the 9B be fitted on one card (the load; the mask, padding and generation checks; the time
#           and the peak memory of a fit step for each way of taking the batch). The known-fact rows are the 4B's here, for their length only.
#   devK    the facts this model knows and its verdict on them (the lean check)
#   devB    dev world 99: the verdict fit, ended at step 816 if it took (0.95), else run to 1,632
#   devC    dev world 99: the readings of the dev fit and of the bare model (the control span, the push at the name)
#   w4V0, w4R0, w4V1, w4T (and w5...)   one scored fit per block; no reading chained
#   w4read, w5read   the readings of a world
#   end     the analysis and the tables (no card)
# V17_ACCUM (the batch of 32 in that many parts), V17_CKPT (1: gradient checkpointing), V17_STEPS, V17_TARGET (the push to which the
# scaled reading scales; 0: none), V17_WORLDS (for the analysis) and V17_CONFIGS (devA) are fixed in the plan and given by launch.sh.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q9
PY=python
cd "${V17H_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with V17H_HOME set
B=$1
ACC=${V17_ACCUM:-1}; CK=${V17_CKPT:-0}; STEPS=${V17_STEPS:-816}; TARGET=${V17_TARGET:-0}
SNAP=$((STEPS / 4))                      # T ends after a quarter of the steps: 17 passes of its 192 rows at 816 steps
TACC=$((ACC / 2)); [ "$TACC" -lt 1 ] && TACC=1     # T's batch is 16 rows: the same rows per part as V
K4=$(pwd)/../V-17f/results/q4/known_99.json
echo "block $B accum $ACC ckpt $CK steps $STEPS target $TARGET"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
W=$(echo "$B" | sed -n 's/^w\([0-9]*\).*/\1/p')
case "$B" in
  devA*)   run check.py --world 99 --mix "$K4" --steps 4 --configs "${V17_CONFIGS:-c1,c2,c4,c8,n8,n16}" --tag "${B#devA}" ;;
  devK)    run known.py --seed 99 --first 6000 ;;
  devB)    run fitb.py --arm V --seed 0 --world 99 --steps 1632 --every 272 --decide 816 --tag dev_ --accum $ACC --ckpt $CK ;;
  devC)    run readb.py --world 99 --fits V_0,bare --tag dev_ --lean ;;
  w?V0)    run fitb.py --arm V --seed 0 --world $W --steps $STEPS --accum $ACC --ckpt $CK ;;
  w?R0)    run fitb.py --arm R --seed 0 --world $W --steps $STEPS --accum $ACC --ckpt $CK ;;
  w?V1)    run fitb.py --arm V --seed 1 --world $W --steps $STEPS --accum $ACC --ckpt $CK ;;
  w?T)     run fitb.py --arm T --seed 0 --world $W --steps $SNAP --snap $SNAP --accum $TACC --ckpt $CK ;;
  w?read)  run readb.py --world $W --lean --target $TARGET ;;
  end)     run analyse.py --worlds "${V17_WORLDS:-4}" ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
