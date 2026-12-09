#!/bin/sh
# V-17g (V-17f's file; added: the block smoke): one block per call for one model, each process after the other on card 1.   V17_MODEL=g2 sh drive.sh BLOCK
#   smoke   (g2) the loader on the card for the first time: load, forward and replies against the library's stock model
#   ref     (q2 only) the reference of size: the 2B's dev verdict fit of V-17d made again (world 99, 816 steps) and its size readings
#   devA    dev world 99, nothing scored: the facts this model knows and its verdict on them; the mask, padding, memory and timing checks
#   devB    dev world 99: the verdict fit, ended at step 816 if it took (0.95), else run to 1,632
#   devC    dev world 99: the readings of the dev fit and of the bare model (the control span, the push at the name)
#   w4fits / w5fits   the scored fits of world 4 / 5: V_0, R_0, V_1, then T to its 17 passes; one process each; no reading chained
#   w4fa, w4fb / w5fa, w5fb   the same four fits in two blocks (V_0, R_0; then V_1, T)
#   w4read / w5read   the readings of world 4 / 5
#   r1fits  the second R fit of both worlds (only if the cap holds: plan);  r1read  its readings
#   end     the analysis and the tables (no card)
# V17_ACCUM (1 or 2: the batch of 32 whole or in two parts), V17_STEPS (816 or 1632) and V17_TARGET (the push to which
# the scaled reading scales; 0: no scaled reading) are fixed in the plan's freeze of the model and given by launch.sh.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
cd "${V17F_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<model>-<block>.sh) with V17F_HOME set
B=$1
ACC=${V17_ACCUM:-1}; STEPS=${V17_STEPS:-816}; TARGET=${V17_TARGET:-0}
SNAP=$((STEPS / 4))                      # T ends after a quarter of the steps: 17 passes of its 192 rows at 816 steps
echo "model $V17_MODEL block $B accum $ACC steps $STEPS target $TARGET"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
fits() { run fitb.py --arm V --seed 0 --world $1 --steps $STEPS --accum $ACC; run fitb.py --arm R --seed 0 --world $1 --steps $STEPS --accum $ACC
         run fitb.py --arm V --seed 1 --world $1 --steps $STEPS --accum $ACC; run fitb.py --arm T --seed 0 --world $1 --steps $SNAP --snap $SNAP; }
case "$B" in
  smoke)   run smoke.py ;;
  ref)     run fitb.py --arm V --seed 0 --world 99 --tag dev_; run readb.py --world 99 --fits V_0,bare --tag dev_ --lean ;;
  devA|devA2|devA3) run known.py --seed 99 --first 6000; run check.py --world 99 --mix known_99.json --steps 20 ;;
  devB)    run fitb.py --arm V --seed 0 --world 99 --steps 1632 --every 136 --decide 816 --tag dev_ --accum $ACC ;;
  devC)    run readb.py --world 99 --fits V_0,bare --tag dev_ --lean ;;
  w4fits)  fits 4 ;;
  w5fits)  fits 5 ;;
  w4fa|w5fa) W=${B%fa}; W=${W#w}      # the same fits in two blocks, where one block would pass the 45 minutes of a claim
           run fitb.py --arm V --seed 0 --world $W --steps $STEPS --accum $ACC; run fitb.py --arm R --seed 0 --world $W --steps $STEPS --accum $ACC ;;
  w4fb|w5fb) W=${B%fb}; W=${W#w}
           run fitb.py --arm V --seed 1 --world $W --steps $STEPS --accum $ACC; run fitb.py --arm T --seed 0 --world $W --steps $SNAP --snap $SNAP ;;
  w4read)  run readb.py --world 4 --lean --target $TARGET ;;
  w5read)  run readb.py --world 5 --fits V_0,V_1,R_0,R_1,T17_0,Tb_0,bare --lean --target $TARGET ;;      # V-17g addendum: two R fits and T at 17 passes beside
  w5fc)    run fitb.py --arm R --seed 1 --world 5 --steps $STEPS --accum $ACC; run fitb.py --arm T --seed 0 --world 5 --steps 204 --name Tb ;;
  w4tb)    run fitb.py --arm T --seed 0 --world 4 --steps 204 --name Tb ;;
  w4tbread) run readb.py --world 4 --fits Tb_0 --lean ;;
  w4r1)    run fitb.py --arm R --seed 1 --world 4 --steps $STEPS --accum $ACC ;;      # V-17g: the second R fit of world 4 alone (one world is run)
  w4r1read) run readb.py --world 4 --fits R_1 --lean --target $TARGET ;;
  r1fits)  run fitb.py --arm R --seed 1 --world 4 --steps $STEPS --accum $ACC; run fitb.py --arm R --seed 1 --world 5 --steps $STEPS --accum $ACC ;;
  r1read)  run readb.py --world 4 --fits R_1 --lean --target $TARGET; run readb.py --world 5 --fits R_1 --lean --target $TARGET ;;
  end)     run analyse.py --worlds ${V17_WORLDS:-4,5} ;;      # V-17g: one world only if the plan's budget rule says so
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
