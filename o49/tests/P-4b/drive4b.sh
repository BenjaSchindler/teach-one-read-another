#!/bin/sh
# P-4b: one block per call.     sh drive4b.sh BLOCK      BLOCK = read (card 1: the one reading pass, no fit) | end (the analysis, no card)
# Family L: P-4's `rest-long` adapters; family U: V-17f's adapters of the same world. Every adapter is read, none is written.
# V17_TINY=1 (tiny4b.sh): the CPU code test, a random four-layer model, world 96, P-4's tiny adapters; nothing of it is a result.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 V17_MODEL=q4
PY=python
cd "${V17F_HOME:-$(dirname "$0")}"
B=$1
W=4; LA=../P-4/results/q4/adapters; UA=../../../round11/premise/V-17f/results/q4/adapters; UV0=V_w4_f0; UV1=V_w4_f1
if [ -n "$V17_TINY" ]; then W=96; LA=../P-4/results/tiny_q4/adapters; UA=$LA; UV0=T_w96_f0; UV1=T17_w96_f0; fi      # tiny: two every-layer adapters stand in for V-17f's V
run() { echo "== $* ($(date +%H:%M:%S))"; $PY "$@" || { ST=$?; echo "block $B exit $ST"; exit $ST; }; }
case "$B" in
  read) run read4b.py --world $W --fits L_V_0=$LA/rest-long_V_w${W}_f0.safetensors,L_V_1=$LA/rest-long_V_w${W}_f1.safetensors,L_R_0=$LA/rest-long_R_w${W}_f0.safetensors,U_V_0=$UA/$UV0.safetensors,U_V_1=$UA/$UV1.safetensors,U_R_0=$UA/R_w${W}_f0.safetensors,bare ;;
  end)  run analyse4b.py ;;
  *) echo "unknown block $B"; exit 2 ;;
esac
echo "block $B exit 0"
