#!/bin/sh
# P-1 (V-17g's file, the blocks of this test): one block per call, each process after the other on card 1.   V17_MODEL=r3 sh drive.sh BLOCK
#   smoke   the model on the card for the first time: what this folder puts on the library's model, against the library's stock model
#   devA    dev world 99, nothing scored: the facts this model knows and its verdict on them; the mask, padding, memory and timing checks
#   devB    dev world 99: the verdict fit, ended at step 816 if it took (0.95), else run to 1,632
#   devC    dev world 99: the readings of the dev fit and of the bare model (the control span, the push at the name)
#   w4fa, w5fa   the scored fits V_0 and R_0 of world 4 / 5; one process each; no reading chained
#   w4fb, w5fb   V_1 and T (a quarter of V's steps: as many passes over the world as V)
#   w4fc, w5fc   the second R fit of a world (only by the plan's budget rule)
#   w4read, w5read     the readings of a world with one R fit;   w4read2, w5read2   with two R fits
#   w4tb, w5tb   beside, only if the fits have 1,632 steps and the cap holds: T at 17 passes (204 steps) and its reading
#   end     the analysis and the tables (no card)
# V17_ACCUM (1 or 2: the batch of 32 whole or in two parts), V17_STEPS (816 or 1632) and V17_TARGET (the push to which
# the scaled reading scales; 0: no scaled reading) are fixed in the plan's freeze and given by launch.sh.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
cd "${V17F_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<model>-<block>.sh) with V17F_HOME set
B=$1
ACC=${V17_ACCUM:-1}; STEPS=${V17_STEPS:-816}; TARGET=${V17_TARGET:-0}
SNAP=$((STEPS / 4))                      # T ends after a quarter of the steps: 17 passes of its 192 rows at 816 steps
echo "model $V17_MODEL block $B accum $ACC steps $STEPS target $TARGET"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
W=$(echo "$B" | sed -n 's/^w\([0-9]*\).*/\1/p')
case "$B" in
  smoke|smoke2)   run smoke.py ;;      # smoke2: again after the ruling on the output map
  devA|devA2)    run known.py --seed 99 --first 6000; run check.py --world 99 --mix known_99.json --steps 20 ;;
  pad2)    export V17_PADTAG=2; run padcheck.py ;;      # the same with a third case: the output map alone in single precision
  pad)     run padcheck.py ;;      # dev, not scored: the padding line of check.py taken apart (padding against batch shape, half against single precision)
  devB)    run fitb.py --arm V --seed 0 --world 99 --steps 1632 --every 136 --decide 816 --tag dev_ --accum $ACC ;;
  devC)    run readb.py --world 99 --fits V_0,bare --tag dev_ --lean ;;
  w4fa|w5fa) run fitb.py --arm V --seed 0 --world $W --steps $STEPS --accum $ACC; run fitb.py --arm R --seed 0 --world $W --steps $STEPS --accum $ACC ;;
  w4fb|w5fb) run fitb.py --arm V --seed 1 --world $W --steps $STEPS --accum $ACC; run fitb.py --arm T --seed 0 --world $W --steps $SNAP --snap $SNAP ;;
  w4fc|w5fc) run fitb.py --arm R --seed 1 --world $W --steps $STEPS --accum $ACC ;;
  w4read|w5read)   run readb.py --world $W --fits V_0,V_1,R_0,T17_0,bare --lean --target $TARGET ;;
  w4read2|w5read2) run readb.py --world $W --fits V_0,V_1,R_0,R_1,T17_0,bare --lean --target $TARGET ;;
  w4x[VR][2-5]|w5x[VR][2-5])     # addendum of 8 Dec: one refit of a fit under its line, under a new fit seed (slot 0: seeds 2, 3; slot 1: seeds 4, 5)
           XA=$(echo "$B" | sed -n 's/^w[0-9]*x\([VR]\)[2-5]$/\1/p'); XS=$(echo "$B" | sed -n 's/^w[0-9]*x[VR]\([2-5]\)$/\1/p')
           run fitb.py --arm $XA --seed $XS --world $W --steps $STEPS --accum $ACC ;;
  w4readx|w5readx)               # addendum of 8 Dec: the readings of a world whose fits are named by launch.sh (V17_FITS)
           test -n "$V17_FITS" || { echo "block $B needs V17_FITS"; exit 2; }
           run readb.py --world $W --fits $V17_FITS --lean --target $TARGET ;;
  w4tb|w5tb) run fitb.py --arm T --seed 0 --world $W --steps 204 --name Tb; run readb.py --world $W --fits Tb_0 --lean ;;
  end)     run analyse.py --worlds ${V17_WORLDS:-4,5} ${V17_USE:+--use $V17_USE} ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
