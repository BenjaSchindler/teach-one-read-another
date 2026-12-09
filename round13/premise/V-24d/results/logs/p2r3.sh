#!/bin/sh
# V-24d: one block of the test.     sh drive.sh BLOCK      (a card block runs as a unit: sh launch.sh BLOCK LIMIT)
#   sim      made-up worlds for the label model (before the freeze; no lab data)        [no card]
#   code     the label model of the 2B's differences, verdict and value-loss            [no card]
#   p1q2 p1q4 p1r3   part 1 read inside the 2B, in the bare 4B, in bare granite         [card 0]
#   rot      the rotation and the controls at the level of the map, 4B and granite      [no card]
#   p2q4 p2r3        part 2 read in the bare 4B, in bare granite                        [card 0]
#   end      the analysis                                                               [no card]
PY=python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "${V24D_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with V24D_HOME set
B=$1
WORLDS=${V24D_WORLDS:-4,5}
FREE=${V24D_NOFREE:+--nofree}
echo "block $B"
run() { M=$1; shift; echo "== $M $* ($(date +%H:%M:%S))"; V17_MODEL=$M $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  sim)   export CUDA_VISIBLE_DEVICES=; run q2 vcode.py --sim ;;
  code)  export CUDA_VISIBLE_DEVICES=; run q2 vcode.py --kind V; run q2 vcode.py --kind T ;;
  p1q2|p1q4|p1r3) run ${B#p1} arm1.py --kinds V,T --worlds $WORLDS $FREE ;;
  rot)   export CUDA_VISIBLE_DEVICES=; run q2 rot.py --tgt q4; run q2 rot.py --tgt r3 ;;
  p2q4|p2r3) run ${B#p2} arm2.py --kinds V,T --worlds $WORLDS $FREE ;;
  end)   export CUDA_VISIBLE_DEVICES=; run q2 analysed.py --selftest; run q2 analysed.py --worlds $WORLDS ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
