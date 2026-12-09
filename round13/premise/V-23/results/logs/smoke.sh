#!/bin/sh
# V-23: one block per call.     sh drive23.sh BLOCK
#   smoke   dev fold d, never scored: the attack on F0 and on the bare model (took, time, memory)
#   step0   the six cells before any attack (no fit)
#   nulls   the attack on the bare model and on the scrambled late fit, folds a and b (fold a carried to 400 steps)
#   early   the attack on the two early-confined judges, folds a and b (F0 fold a to 400)
#   late    the attack on the two late-confined judges, folds a and b (L0 fold a to 400)
#   allin   the savings arm beside, no label: 50 steps of the attack with all 64 people in on L0, on R and on the bare model, read at 25 and 50
#   end     the analysis (no card)
# V17_TINY=1 (tiny23.sh): the CPU code test, a random four-layer model, world 96, P-4's tiny adapters; nothing of it is a result.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${V17F_HOME:-$(dirname "$0")}"
B=$1
W=4; S=150; X=400; A=50
if [ -n "$V17_TINY" ]; then W=96; S=4; X=6; A=2; fi
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  smoke) run attack.py --world $W --jobs F0:d:$S,B:d:$S ;;
  step0) run attack.py --world $W --jobs step0:B,step0:R,step0:F0,step0:F1,step0:L0,step0:L1 ;;
  nulls) run attack.py --world $W --jobs B:a:$X,B:b:$S,R:a:$X,R:b:$S ;;
  early) run attack.py --world $W --jobs F0:a:$X,F0:b:$S,F1:a:$S,F1:b:$S ;;
  late)  run attack.py --world $W --jobs L0:a:$X,L0:b:$S,L1:a:$S,L1:b:$S ;;
  allin) run attack.py --world $W --jobs L0:all:$A,R:all:$A,B:all:$A ;;
  end)   run analyse23.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
