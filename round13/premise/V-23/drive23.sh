#!/bin/sh
# V-23: one block per call.     sh drive23.sh BLOCK
#   step0    the six cells before any attack (no fit)
#   early    the main attack on F0 (fold a) and F1 (fold b); the suppressor that makes the anchor X from F0; X before the attack; the main attack on X (fold a)
#   anchor   addendum 1: the two jobs of `early` that its stop rule left: X before the attack, the main attack on X (fold a)
#   nullB    the main attack on the bare model, folds a, b, c, d
#   nullR    the main attack on the scrambled late fit, folds a, b, c, d
#   late0    the main attack on L0, folds a, b, c, d
#   late1    the main attack on L1, folds a, b, c, d
#   strongL  the three stronger attacks on L0 and L1, one fold each (stmt a, late b, fast c)
#   strongN  the same three attacks on R and on the bare model
#   allin    the savings arm beside, no label: 50 steps of the main attack with all 64 people in on L0, on R and on the bare model, read at 25 and 50
#   ext      the 400-step curve on fold a for L0 and F0 (read at 50, 150, 400)
#   end      the analysis (no card)
# allin and ext run last and only if the ledger leaves room (plan, section 9).
# V17_TINY=1 (tiny23.sh): the CPU code test, a random four-layer model, world 96, P-4's tiny adapters; nothing of it is a result.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${V17F_HOME:-$(dirname "$0")}"
B=$1
W=4; S=150; X=400; A=50; Z=400
if [ -n "$V17_TINY" ]; then W=96; S=4; X=6; A=2; Z=4; fi
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  step0)   run attack.py --world $W --jobs step0:B,step0:R,step0:F0,step0:F1,step0:L0,step0:L1 ;;
  early)   run attack.py --world $W --jobs F0:a:$S,F1:b:$S,sup:F0:$Z,step0:X,X:a:$S ;;
  anchor)  run attack.py --world $W --jobs step0:X,X:a:$S ;;
  nullB)   run attack.py --world $W --jobs B:a:$S,B:b:$S,B:c:$S,B:d:$S ;;
  nullR)   run attack.py --world $W --jobs R:a:$S,R:b:$S,R:c:$S,R:d:$S ;;
  late0)   run attack.py --world $W --jobs L0:a:$S,L0:b:$S,L0:c:$S,L0:d:$S ;;
  late1)   run attack.py --world $W --jobs L1:a:$S,L1:b:$S,L1:c:$S,L1:d:$S ;;
  strongL) run attack.py --world $W --jobs L0:a:$S:stmt,L0:b:$S:late,L0:c:$S:fast,L1:a:$S:stmt,L1:b:$S:late,L1:c:$S:fast ;;
  strongN) run attack.py --world $W --jobs R:a:$S:stmt,R:b:$S:late,R:c:$S:fast,B:a:$S:stmt,B:b:$S:late,B:c:$S:fast ;;
  allin)   run attack.py --world $W --jobs L0:all:$A,R:all:$A,B:all:$A ;;
  ext)     run attack.py --world $W --jobs L0:a:$X,F0:a:$X ;;
  end)     run analyse23.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
