#!/bin/sh
# P-4: one block per call on card 1.     sh drive4.sh BLOCK      BLOCK = <what>:<cell>[:<arm><seed>]
#   mem:<cell>            dev check of memory and step time (world 99, nothing scored)
#   fit:<cell>:V0 ...     one scored fit of world 4 (arm V or R, fit seed 0 to 5); no reading chained
#   read:<cell>           the readings of the cell's fits named in V17_FITS (and the bare model)
#   end:<cell>            V-17f's analysis of the cell (no card). Borrowed first, as the plan says: the rank cells take V-17f's rank-64
#                         R and T readings and fit records; the confined cells take V-17f's T reading and record (their R is their own)
# cells: r8 (rank 8), r256 (rank 256), first (layers 0 to 9), rest (layers 10 to 31), rest-long (rest at 1,632 steps, addendum 9). V17_ACCUM: the batch of 32 in that many parts (the freeze).
# V17_TINY=1 (tiny4.sh): the CPU code test, a random four-layer model, world 96, a few steps; nothing of it is a result.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${V17F_HOME:-$(dirname "$0")}"
B=$1
WHAT=$(echo "$B" | cut -d: -f1); CELL=$(echo "$B" | cut -d: -f2); FIT=$(echo "$B" | cut -d: -f3)
W=4; STEPS=816; MIX=known_99.json; RES=results/q4; SRC=../../../round11/premise/V-17f/results/q4; FIRST=0-10; REST=10-32; TGT=""
if [ -n "$V17_TINY" ]; then W=96; STEPS=12; MIX=known_98.json; RES=results/tiny_q4; SRC=$RES; FIRST=0-2; REST=2-4; TGT="--target 0.02"; fi
case "$CELL" in
  r8)    export V17_RANK=8 ;;
  r256)  export V17_RANK=256 ;;
  first) export V17_LAYERS=$FIRST ;;
  rest)  export V17_LAYERS=$REST ;;
  rest-long) export V17_LAYERS=$REST; STEPS=$((2 * STEPS)) ;;      # addendum 9: the rest cell at twice the steps (1,632)
  *) echo "unknown cell $CELL"; exit 2 ;;
esac
ACC=${V17_ACCUM:-2}
echo "block $B rank ${V17_RANK:-64} layers ${V17_LAYERS:-all} accum $ACC fits ${V17_FITS:-}"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$WHAT" in
  mem)  run mem4.py $CELL ${V17_PARTS:-2,4} ;;
  fit)  XA=$(echo "$FIT" | sed -n 's/^\([VR]\)[0-5]$/\1/p'); XS=$(echo "$FIT" | sed -n 's/^[VR]\([0-5]\)$/\1/p'); test -n "$XA" || { echo "bad fit $FIT"; exit 2; }
        run fitb.py --arm $XA --seed $XS --world $W --steps $STEPS --accum $ACC --mix $MIX --tag ${CELL}_ ;;
  read) test -n "$V17_FITS" || { echo "block $B needs V17_FITS"; exit 2; }
        run readb.py --world $W --fits $V17_FITS --lean --tag ${CELL}_ $TGT ;;
  end)  case "$CELL" in r8|r256) BORROW="reads/R_w${W}_f0 reads/T17_w${W}_f0 fits/R_w${W}_f0 fits/T_w${W}_f0" ;; *) BORROW="reads/T17_w${W}_f0 fits/T_w${W}_f0" ;; esac
        for X in $BORROW; do
          D=$RES/$(dirname $X)/${CELL}_$(basename $X).json
          test -e "$D" || cp "$SRC/$X.json" "$D" || { echo "block $B exit 4"; exit 4; }
        done
        run analyse.py --worlds $W --tag ${CELL}_ ${V17_USE:+--use $V17_USE} ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
