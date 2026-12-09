#!/bin/sh
# P-10 (o49), parts B and C: one block per call, each process after the other on one card.   sh drive.sh BLOCK
#   smoke   before the freeze, dev world 99, nothing scored: 12 steps of arm S and the reader on it and on the bare model
#   cfits   part C: the shifted-truth fits S_0 and S_1 of world 4 (816 steps each, one process each); no reading chained
#   cfit2, cfit3   a refit under fit seed 2 or 3 (PLAN: only for a fit under its line)
#   cread   part C: the readings of the S fits of world 4 (P10_SFITS, default S_0,S_1)
#   bread4, bread5   part B: the readings of W4's saved adapters and of the bare model, world 4 / 5
#   end     the analysis (no card)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${P10_HOME:-$(dirname "$0")}"
B=$1
SF=${P10_SFITS:-S_0,S_1}
echo "block $B ($(date +%H:%M:%S))"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  smoke)  run fitc.py --arm S --seed 0 --world 99 --steps 12 --accum 2 --tag dev_; run readc.py --world 99 --fits S_0,bare --tag dev_ ;;
  cfits)  run fitc.py --arm S --seed 0 --world 4 --steps 816 --accum 2; run fitc.py --arm S --seed 1 --world 4 --steps 816 --accum 2 ;;
  cfit2)  run fitc.py --arm S --seed 2 --world 4 --steps 816 --accum 2 ;;
  cfit3)  run fitc.py --arm S --seed 3 --world 4 --steps 816 --accum 2 ;;
  cread)  run readc.py --world 4 --fits $SF ;;
  bread4) run readc.py --world 4 --fits V_0,V_1,R_0,bare ;;
  bread5) run readc.py --world 5 --fits V_0,V_1,R_0,bare ;;
  end)    run analyse.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
