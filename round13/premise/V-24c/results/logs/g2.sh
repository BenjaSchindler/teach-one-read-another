#!/bin/sh
# V-24c: one block per unit.     sh drive.sh BLOCK
#   sets     the training names, three times V-24's                                   [no card]
#   send     2B: new names' states; the sender's states and differences reduced       [card 0]
#   o7 | r3 | g2      the receiver's bare passes                                       [card 0]
#   maps_o7 | maps_r3 | maps_g2    the maps 2B -> receiver and the control's pairs     [no card]
#   o7V o7T | r3V r3T | g2V g2T    the arms                                            [card 0]
#   four     4B: new names' states                                                     [card 0]
#   maps3    the 2B -> 4B maps on three times the names                                [no card]
#   ceil     part (ii) on the 4B, verdict and value-loss                               [card 0]
#   end      the analysis                                                              [no card]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${V24_PY:-python}      # V24_PY=echo prints the commands (a dry run of the driver)
cd "${V24C_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with V24C_HOME set
B=$1
WORLDS=${V24C_WORLDS:-4,5}
echo "block $B"
run() { M=$1; shift; echo "== $M $* ($(date +%H:%M:%S))"; V17_MODEL=$M $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  sets)  export CUDA_VISIBLE_DEVICES=; run q2 sets3.py ;;
  send)  run q2 prepc.py --job sender ;;
  four)  run q4 prepc.py --job within ;;
  o7|r3|g2) run $B prepc.py --job recv ;;
  maps_o7|maps_r3|maps_g2) export CUDA_VISIBLE_DEVICES=; run q2 mapsc.py --tgt ${B#maps_} ;;
  maps3) export CUDA_VISIBLE_DEVICES=; run q2 mapsc.py --within ;;
  o7V|r3V|g2V) run ${B%V} armc.py --kind V --worlds $WORLDS ;;
  o7T|r3T|g2T) run ${B%T} armc.py --kind T --worlds $WORLDS ;;
  ceil)  run q4 ceil.py --kinds V,T --worlds $WORLDS ;;
  ceilfix) run q4 ceil.py --kinds T --worlds $WORLDS --fix ;;      # 9 Dec, CORRECTION.md: value-loss, chosen and V-24's recipe at 5 -> 5
  end)   export CUDA_VISIBLE_DEVICES=; run q2 analysec.py --worlds $WORLDS ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
