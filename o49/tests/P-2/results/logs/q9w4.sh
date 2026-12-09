#!/bin/sh
# P-2: one block per call, one process, on card 0.   sh drive.sh BLOCK      (the model is the block's first two letters)
#   q4devF   dev world 99, nothing scored: the 4B's verdict fit by W4's recipe (816 steps, the batch in two parts), for the wordings
#   q4devR   dev world 99: the P-2 readings of that fit and of the bare 4B (the bare replies against W4's stored dev reading)
#   q4devB   dev world 99: the 4B's dev fit and the bare model read again with the verdict words banned from the output (that part alone)
#   q9devR   dev world 99: the P-2 readings of the bare 9B on the first 16 people (memory and time of every path; nothing scored)
#   q4w4, q4w5, q9w4   the scored readings of a world: W4's (4B) or V-17h's (9B) adapters V_0, V_1, R_0 and the bare model
#   end      the analysis and the tables (no card)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
cd "${P2_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with P2_HOME set
B=$1
export V17_MODEL=$(echo "$B" | cut -c1-2)
F4=$(pwd)/../../../round11/premise/V-17f/results/q4
echo "block $B model $V17_MODEL"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  q4devF)  run fitb.py --arm V --seed 0 --world 99 --steps 816 --tag dev_ --accum 2 --mix "$F4/known_99.json" ;;
  q4devR)  run readp.py --world 99 --fits V_0,bare --src own --tag dev_ --ref_bare "$F4/reads/dev_bare_w99.json" ;;
  q9devR)  run readp.py --world 99 --fits bare --tag dev_ --people 16 ;;
  q4devB)  run readp.py --world 99 --fits V_0,bare --src own --tag dev2_ --atag dev_ --parts banned ;;
  q4w4|q4w5|q9w4|q9w5) run readp.py --world "${B#q?w}" ;;
  end)     export V17_MODEL=q4; run analyse.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
