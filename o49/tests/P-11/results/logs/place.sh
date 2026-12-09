#!/bin/sh
# P-11 (o49): one block per call, each process after the other on one card.   sh drive.sh BLOCK
#   smoke   before the freeze, dev world 99, nothing scored: 12 steps of arm b, the reader on it and on the bare model
#   bfits   arm b: Vb_0 (with the curve of its checks every 136 steps), then Vb_1; no reading chained
#   afits   arm a: Va_0, Va_1
#   nullb   the scrambled null of arm b, Rb_0;   nulla   the scrambled null of arm a, Ra_0 (only if the cap holds)
#   refit   one fit again under another fit seed: P11_REFIT="V b 2" (arm, variant, seed)
#   read    the readings of world 11 (P11_FITS)
#   end     the analysis (no card)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${P11_HOME:-$(dirname "$0")}"
B=$1
FITS=${P11_FITS:-Va_0,Va_1,Vb_0,Vb_1,Rb_0,bare}
echo "block $B ($(date +%H:%M:%S))"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
fit() { run fit11.py --arm $1 --variant $2 --seed $3 --world 11 --steps 816 --accum 2 $4 $5; }
case "$B" in
  smoke)  run fit11.py --arm V --variant b --seed 0 --world 99 --steps 12 --accum 2 --tag dev_; run read11.py --world 99 --fits Vb_0,bare --tag dev_ ;;
  bfits)  fit V b 0 --every 136; fit V b 1 ;;
  afits)  fit V a 0; fit V a 1 ;;
  nullb)  fit R b 0 ;;
  nulla)  fit R a 0 ;;
  refit)  set -- $P11_REFIT; fit $1 $2 $3 ;;
  read)   run read11.py --world 11 --fits $FITS ;;
  # addendum 1 (8 Dec): arm b again at 1,632 steps, files tagged long_; one fit per block (a turn on the card is 45 minutes)
  lb0)    run fit11.py --arm V --variant b --seed 0 --world 11 --steps 1632 --accum 2 --tag long_ ;;
  lb1)    run fit11.py --arm V --variant b --seed 1 --world 11 --steps 1632 --accum 2 --tag long_ ;;
  lb2)    run fit11.py --arm V --variant b --seed 2 --world 11 --steps 1632 --accum 2 --tag long_ ;;
  lnull)  run fit11.py --arm R --variant b --seed 0 --world 11 --steps 1632 --accum 2 --tag long_ ;;
  lread)  run read11.py --world 11 --fits $FITS --tag long_; run read11.py --world 11 --fits $FITS --tag long_ --where ;;
  # addendum 2 (8 Dec): the verdict margins by where the fit acts, arm a's fits and null as the reference
  wherea) run read11.py --world 11 --fits Va_0,Va_1,Ra_0 --where ;;
  # addendum 3 (8 Dec, after arm b's result): the fit at the value's tokens, the relation's words, the last position
  place)  run read11c.py --world 11 --fits Vb_0,Vb_1 --tag long_ ;;
  end)    run analyse11.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
