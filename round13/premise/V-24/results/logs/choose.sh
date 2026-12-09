#!/bin/sh
# V-24: one block per call.     sh drive.sh BLOCK
#   fits4 | fits5   the 2B's verdict fits of a world made again (P-6's recipe and seeds): V_0, V_1, R_0, a process each   [card 0]
#   two4  | two5    Qwen3.5-2B: (world 4: the bare passes, prep.py) and its fits' differences, diff.py                      [card 0]
#   four4 | four5   Qwen3.5-4B: (world 4: the bare passes) and W4's V-17f fits' differences                                 [card 0]
#   maps            the sets, the ridge maps, the span diagnostic of world 4                                                [no card]
#   choose          the layers and the scale on world 4's 16 selection people (4B)                                          [card 0]
#   score4          the scored pass of world 4 with the positive control and the replacement line (4B)                      [card 0]
#   rider           K2's rider (2B)                                                                                         [card 0]
#   span5, score5   world 5 with world 4's choice                                                                           [no card], [card 0]
#   end             the analysis                                                                                            [no card]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${V24_PY:-python}      # V24_PY=echo prints the commands (a dry run of the driver)
cd "${V24_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with V24_HOME set
B=$1
echo "block $B"
run() { M=$1; shift; echo "== $M $* ($(date +%H:%M:%S))"; V17_MODEL=$M $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
fits() { for F in "V 0" "V 1" "R 0"; do set -- $F; run q2 fitb.py --arm $1 --seed $2 --world $W --steps 816; done; }
case "$B" in
  fits4) W=4; fits ;;
  fits5) W=5; fits ;;
  two4)  run q2 prep.py; run q2 diff.py --world 4 ;;
  four4) run q4 prep.py; run q4 diff.py --world 4 ;;
  four4b) run q4 diff.py --world 4 ;;      # four4's second half again (its first run stopped on a wrong adapter path, before any reading)
  two5)  run q2 diff.py --world 5 ;;
  four5) run q4 diff.py --world 5 ;;
  maps)  export CUDA_VISIBLE_DEVICES=; run q2 maps.py; run q2 span.py --world 4 ;;
  span5) export CUDA_VISIBLE_DEVICES=; run q2 span.py --world 5 ;;
  choose) run q4 choose.py --world 4 ;;
  score4) run q4 score.py --world 4 --control ;;
  score5) run q4 score.py --world 5 ;;
  rider) run q2 rider.py ;;
  end)   export CUDA_VISIBLE_DEVICES=; run q2 analyse24.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
