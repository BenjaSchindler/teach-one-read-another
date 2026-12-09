#!/bin/sh
# P-1b (P-1's file, the blocks of this test): one block per call, each process after the other on card 1.   V17_MODEL=o7 sh drive.sh BLOCK
#   smoke   the model on the card for the first time: what this folder puts on the library's model, against the library's stock model
#   devA    dev world 99, nothing scored: the facts this model knows and its verdict on them; the mask, padding, memory and timing checks;
#           the padding diagnostic of P-1 (padded / equal length / one row; the output map in half and in single precision)
#   devB    dev world 99: the verdict fit, ended at step 816 if it took (0.95), else run to 1,632
#   devC    dev world 99: the readings of the dev fit and of the bare model (the control span, the push at the name)
#   w4V0, w4R1, w5V2 ...   one scored fit: world, arm (V or R), fit seed (0, 1; refits 2 to 5 by the plan's refit rule); no reading chained
#   w4T, w5T               the value-loss fit T (a quarter of V's steps: as many passes over the world as V)
#   w4readx, w5readx       the readings of a world; the fits are named at the launch (V17_FITS)
#   end     the analysis and the tables (no card)
# V17_ACCUM (the batch of 32 in that many parts), V17_CKPT (1: gradient checkpointing in the fits), V17_STEPS (816 or 1632) and
# V17_TARGET (the push to which the scaled reading scales; 0: no scaled reading) are fixed in the plan's freeze and given by launch.sh.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
cd "${V17F_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<model>-<block>.sh) with V17F_HOME set
B=$1
ACC=${V17_ACCUM:-2}; CK=${V17_CKPT:-1}; STEPS=${V17_STEPS:-816}; TARGET=${V17_TARGET:-0}
SNAP=$((STEPS / 4))                      # T ends after a quarter of the steps: 17 passes of its 192 rows at 816 steps
echo "model $V17_MODEL block $B accum $ACC ckpt $CK steps $STEPS target $TARGET fits ${V17_FITS:-}"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
W=$(echo "$B" | sed -n 's/^w\([0-9]*\).*/\1/p')
case "$B" in
  smoke|smoke2)   run smoke.py ;;
  devA|devA2)    run known.py --seed 99 --first 6000; run check.py --world 99 --mix known_99.json --steps 20; run padcheck.py ;;
  devB|devB2)    run fitb.py --arm V --seed 0 --world 99 --steps ${V17_DEVSTEPS:-816} --every 136 --decide 816 --tag dev_ --accum $ACC --ckpt $CK ;;
  devC|devC2)    run readb.py --world 99 --fits V_0,bare --tag dev_ --lean ;;
  w4[VR][0-5]|w5[VR][0-5])
           XA=$(echo "$B" | sed -n 's/^w[0-9]*\([VR]\)[0-5]$/\1/p'); XS=$(echo "$B" | sed -n 's/^w[0-9]*[VR]\([0-5]\)$/\1/p')
           run fitb.py --arm $XA --seed $XS --world $W --steps $STEPS --accum $ACC --ckpt $CK ;;
  w4T|w5T) run fitb.py --arm T --seed 0 --world $W --steps $SNAP --snap $SNAP --accum ${V17_TACCUM:-1} --ckpt $CK ;;
  w4readx|w5readx)
           test -n "$V17_FITS" || { echo "block $B needs V17_FITS"; exit 2; }
           run readb.py --world $W --fits $V17_FITS --lean --target $TARGET ;;
  end)     run analyse.py --worlds ${V17_WORLDS:-4} ${V17_USE:+--use $V17_USE} ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
