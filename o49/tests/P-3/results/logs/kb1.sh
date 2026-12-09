#!/bin/sh
# P-3: one block per call on card 0, every fit and every reading a process of its own.   sh drive.sh BLOCK
# (the model is the block's first two letters)
#   q2dev  dev world 99, nothing scored: a fit without a half and a fit with the first-letter half, with their curves; their readings and the bare model's
#   q2a    scored world 4, the 2B: V0 x2, V2 x2, V5 x2, then R0 if a V0 fit took (section 9)
#   q2b    V16 x2, K16 x2          q2c    L16 x2, D16 x2          q2d    R16, then the readings of the sixteen fits and the bare model
#   q4dev  dev world 99: a fit without a half on the 4B with its curve; its reading and the bare model's
#   q4a    scored world 4, the 4B: V0 x2, R0 if a V0 fit took          q4b    L16 x2 (two parts a step)
#   q4c    the readings of the 4B's fits and the bare model, then of W4's kept fits of V-17f (the usual recipe: V_0, V_1, R_0; read only)
#   q4cn   as q4c without L16 (if q4b was not run)
#   end    the analysis and the tables (no card)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=python
cd "${P3_HOME:-$(dirname "$0")}"      # a unit runs its own copy of this file (results/logs/<block>.sh) with P3_HOME set
B=$1
export V17_MODEL=$(echo "$B" | cut -c1-2)
F4=$(pwd)/../../../round11/premise/V-17f/results/q4/adapters
echo "block $B model $V17_MODEL"
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
fits() { for C in "$@"; do for S in 0 1; do run fit3.py --cell "$C" --seed $S --world 4 $ACC; done; done; }
ACC=""
# PLAN section 9: the scrambled fit without a half (R0) is fitted only if a V0 fit of this model ended with took of 0.75 or more
v0took() { $PY -c 'import json, sys; t = [json.load(open(f))["end"]["took"] for f in sys.argv[1:]]; print("V0 took at the end", t); sys.exit(0 if max(t) >= 0.75 else 1)' "$@"; }
r0() { if v0took "results/$V17_MODEL/fits/V0_w4_f0.json" "results/$V17_MODEL/fits/V0_w4_f1.json"; then run fit3.py --cell R0 --seed 0 --world 4; else echo "== R0 is not fitted: no V0 fit took (section 9)"; fi; }
r0s() { if [ -e "results/$V17_MODEL/adapters/R0_w4_f0.safetensors" ]; then echo "R0_0,"; fi; }
case "$B" in
  q2dev) run fit3.py --cell V0 --seed 0 --world 99 --every 136 --tag dev_
         run fit3.py --cell L16 --seed 0 --world 99 --every 136 --tag dev_
         run read3.py --world 99 --fits V0_0,L16_0,bare --tag dev_ ;;
  q2a)   fits V0 V2 V5; r0 ;;
  q2b)   fits V16 K16 ;;
  q2c)   fits L16 D16 ;;
  q2d)   run fit3.py --cell R16 --seed 0 --world 4
         run read3.py --world 4 --fits V0_0,V0_1,V2_0,V2_1,V5_0,V5_1,V16_0,V16_1,K16_0,K16_1,L16_0,L16_1,D16_0,D16_1,$(r0s)R16_0,bare ;;
  q4dev) run fit3.py --cell V0 --seed 0 --world 99 --every 136 --tag dev_
         run read3.py --world 99 --fits V0_0,bare --tag dev_ ;;
  q4a)   fits V0; r0 ;;
  q4b)   ACC="--accum 2"; fits L16 ;;
  q4c)   run read3.py --world 4 --fits V0_0,V0_1,L16_0,L16_1,$(r0s)bare
         run read3.py --world 4 --fits V_0,V_1,R_0 --src "$F4" ;;
  q4cn)  run read3.py --world 4 --fits V0_0,V0_1,$(r0s)bare
         run read3.py --world 4 --fits V_0,V_1,R_0 --src "$F4" ;;
  end)   export V17_MODEL=q2; run analyse3.py ;;
  # P-3b (PLAN section 10; the model is the 2B): kb1 the two long scrambled-half fits; kb2 the null fit if a fit may take, then the readings; endb the analysis
  kb1)   export V17_MODEL=q2; for S in 0 1; do run fit3.py --cell K16 --seed $S --world 4 --steps 1632 --every 408 --tag long_; done ;;
  kb2)   export V17_MODEL=q2; RK=""
         if $PY -c 'import json, sys; t = [json.load(open(f))["end"]["took"] for f in sys.argv[1:]]; print("K16 took at the end", t); sys.exit(0 if max(t) >= 0.85 else 1)' results/q2/fits/long_K16_w4_f0.json results/q2/fits/long_K16_w4_f1.json; then
           run fit3.py --cell RK16 --seed 0 --world 4 --steps 1632 --tag long_; RK="RK16_0,"
         else echo "== RK16 is not fitted: no long K16 fit ended at 0.85 or more (section 10)"; fi
         run read3b.py --world 4 --fits K16_0,K16_1,${RK}bare --tag long_ ;;
  endb)  export V17_MODEL=q2; run analyse3b.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
